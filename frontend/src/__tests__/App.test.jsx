import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "../App.jsx";
import { analysis, jsonResponse, lasagna, mockFetch, pizza } from "./fixtures.js";

beforeAll(() => {
  URL.createObjectURL = vi.fn(() => "blob:preview");
  URL.revokeObjectURL = vi.fn();
});

const photo = () => new File(["fake"], "dinner.jpg", { type: "image/jpeg" });

function baseRoutes(extra = {}) {
  return {
    "GET /api/history": () => jsonResponse([]),
    "POST /api/analyze": () => jsonResponse(analysis),
    ...extra,
  };
}

test("uploading a photo shows the prediction, estimated portion and calories", async () => {
  mockFetch(baseRoutes());
  render(<App />);

  await userEvent.upload(screen.getByLabelText(/upload a food photo/i), photo());

  expect(await screen.findByRole("heading", { name: "Pizza" })).toBeInTheDocument();
  expect(screen.getByText(/estimated 150 g from the photo/i)).toBeInTheDocument();
  expect(screen.getByText("399")).toBeInTheDocument(); // 266 kcal/100 g × 1.5
  expect(screen.getByRole("radio", { name: /pizza/i })).toBeChecked();
});

test("moving the portion slider rescales nutrition without calling the API", async () => {
  const fetchSpy = mockFetch(baseRoutes());
  render(<App />);
  await userEvent.upload(screen.getByLabelText(/upload a food photo/i), photo());
  await screen.findByRole("heading", { name: "Pizza" });
  const callsBefore = fetchSpy.mock.calls.length;

  await userEvent.click(screen.getByRole("button", { name: "100 g" }));

  expect(screen.getByText("266")).toBeInTheDocument();
  expect(fetchSpy.mock.calls.length).toBe(callsBefore);
});

test("choosing another prediction switches the food", async () => {
  mockFetch(baseRoutes({ "GET /api/foods/lasagna": () => jsonResponse({ food: lasagna, nutrition: {} }) }));
  render(<App />);
  await userEvent.upload(screen.getByLabelText(/upload a food photo/i), photo());
  await screen.findByRole("heading", { name: "Pizza" });

  await userEvent.click(screen.getByRole("radio", { name: /lasagna/i }));

  expect(await screen.findByRole("heading", { name: "Lasagna" })).toBeInTheDocument();
  expect(screen.getByText("248")).toBeInTheDocument(); // 165 × 1.5, portion kept
});

test("asking a question sends the food, grams and analysis id", async () => {
  const fetchSpy = mockFetch(
    baseRoutes({
      "POST /api/ask": () => jsonResponse({ answer: "About 17 g of protein.", intent: "nutrient", source: "rules", grams: 150 }),
    }),
  );
  render(<App />);
  await userEvent.upload(screen.getByLabelText(/upload a food photo/i), photo());
  await screen.findByRole("heading", { name: "Pizza" });

  await userEvent.type(screen.getByLabelText(/your question/i), "How much protein?");
  await userEvent.click(screen.getByRole("button", { name: "Ask" }));

  expect(await screen.findByText("About 17 g of protein.")).toBeInTheDocument();
  const [, options] = fetchSpy.mock.calls.find(([url]) => url.endsWith("/api/ask"));
  expect(JSON.parse(options.body)).toEqual({ question: "How much protein?", food: "pizza", grams: 150, analysis_id: 7 });
});

test("shows the server's error message when analysis fails", async () => {
  mockFetch(baseRoutes({ "POST /api/analyze": () => jsonResponse({ detail: "That file isn't a readable image." }, 400) }));
  render(<App />);

  await userEvent.upload(screen.getByLabelText(/upload a food photo/i), photo());

  expect(await screen.findByRole("alert")).toHaveTextContent("That file isn't a readable image.");
});

test("rejects unsupported file types before uploading", async () => {
  const fetchSpy = mockFetch(baseRoutes());
  render(<App />);

  await userEvent.upload(screen.getByLabelText(/upload a food photo/i), new File(["x"], "a.gif", { type: "image/gif" }), {
    applyAccept: false,
  });

  expect(screen.getByRole("alert")).toHaveTextContent(/JPEG, PNG or WebP/);
  expect(fetchSpy.mock.calls.some(([url]) => url.endsWith("/api/analyze"))).toBe(false);
});

test("looking up a food by name shows it without a photo", async () => {
  mockFetch(baseRoutes({ "GET /api/foods": () => jsonResponse([pizza]) }));
  render(<App />);

  await userEvent.type(screen.getByLabelText(/search foods/i), "piz");
  const results = await screen.findByRole("list");
  await userEvent.click(within(results).getByRole("button", { name: /pizza/i }));

  expect(await screen.findByRole("heading", { name: "Pizza" })).toBeInTheDocument();
  expect(screen.getByText("532")).toBeInTheDocument(); // one 200 g serving
});

test("shows recent analyses from history", async () => {
  mockFetch(
    baseRoutes({
      "GET /api/history": () =>
        jsonResponse([
          {
            analysis_id: 1,
            created_at: new Date().toISOString().slice(0, 19),
            food: "pizza",
            display_name: "Pizza",
            confidence: 0.9,
            estimated_grams: 200,
            calories: 532,
            questions_asked: 2,
          },
        ]),
    }),
  );
  render(<App />);

  const history = await screen.findByRole("region", { name: /recent analyses/i });
  await waitFor(() => expect(history).toHaveTextContent("532 kcal · 2 questions"));
});

test("warns when the model is not confident", async () => {
  const unsure = {
    ...analysis,
    predictions: [
      { name: "pizza", display_name: "Pizza", probability: 0.22 },
      { name: "lasagna", display_name: "Lasagna", probability: 0.12 },
    ],
  };
  mockFetch(baseRoutes({ "POST /api/analyze": () => jsonResponse(unsure) }));
  render(<App />);
  await userEvent.upload(screen.getByLabelText(/upload a food photo/i), photo());
  expect(await screen.findByText(/not sure about this one \(22% confident\)/i)).toBeInTheDocument();
});

test("does not warn when the model is confident", async () => {
  mockFetch(baseRoutes());
  render(<App />);
  await userEvent.upload(screen.getByLabelText(/upload a food photo/i), photo());
  await screen.findByRole("heading", { name: "Pizza" });
  expect(screen.queryByText(/not sure about this one/i)).not.toBeInTheDocument();
});
