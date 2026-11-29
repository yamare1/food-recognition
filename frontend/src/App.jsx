import { useCallback, useEffect, useState } from "react";
import { analyzeImage, getFood, getHistory } from "./api.js";
import AskPanel from "./components/AskPanel.jsx";
import FoodSearch from "./components/FoodSearch.jsx";
import HistoryList from "./components/HistoryList.jsx";
import NutritionPanel from "./components/NutritionPanel.jsx";
import PredictionList from "./components/PredictionList.jsx";
import UploadZone from "./components/UploadZone.jsx";

// Below this top-1 probability, the UI tells the user the model is unsure.
const LOW_CONFIDENCE = 0.4;

export default function App() {
  const [previewUrl, setPreviewUrl] = useState(null);
  const [analysis, setAnalysis] = useState(null);
  const [food, setFood] = useState(null);
  const [grams, setGrams] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState([]);

  const refreshHistory = useCallback(() => {
    getHistory()
      .then(setHistory)
      .catch(() => {});
  }, []);

  useEffect(refreshHistory, [refreshHistory]);

  // Free the object URL for the previous photo.
  useEffect(() => () => previewUrl && URL.revokeObjectURL(previewUrl), [previewUrl]);

  async function handleFile(file) {
    setPreviewUrl(URL.createObjectURL(file));
    setBusy(true);
    setError("");
    setAnalysis(null);
    setFood(null);
    try {
      const result = await analyzeImage(file);
      setAnalysis(result);
      setFood(result.food);
      setGrams(result.portion.grams);
      refreshHistory();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleCorrection(name) {
    try {
      const { food: corrected } = await getFood(name);
      setFood(corrected);
    } catch (err) {
      setError(err.message);
    }
  }

  function handlePick(picked) {
    setAnalysis(null);
    setPreviewUrl(null);
    setError("");
    setFood(picked);
    setGrams(picked.serving_g);
  }

  return (
    <div className="app">
      <header className="masthead">
        <h1>Plate</h1>
        <p>Snap a meal. Get the dish, the portion and what&apos;s in it.</p>
      </header>

      <main className="layout">
        <div className="column">
          <UploadZone onFile={handleFile} busy={busy} previewUrl={previewUrl} />
          <FoodSearch onPick={handlePick} />
          {error && (
            <p className="error" role="alert">
              {error}
            </p>
          )}
          {analysis && analysis.predictions[0].probability < LOW_CONFIDENCE && (
            <p className="notice">
              Not sure about this one ({Math.round(analysis.predictions[0].probability * 100)}% confident). Pick the
              right dish below, or search for it by name.
            </p>
          )}
          {analysis && food && (
            <PredictionList predictions={analysis.predictions} selected={food.name} onSelect={handleCorrection} />
          )}
          {analysis?.classifier === "stub" && (
            <p className="notice">Demo mode: the classifier is a placeholder, so predictions are not real.</p>
          )}
          <HistoryList items={history} />
        </div>

        <div className="column">
          {food ? (
            <>
              <NutritionPanel
                food={food}
                grams={grams}
                onGramsChange={setGrams}
                estimatedGrams={analysis?.food.name === food.name ? analysis.portion.grams : null}
              />
              <AskPanel key={food.name} food={food} grams={grams} analysisId={analysis?.analysis_id} />
            </>
          ) : (
            <div className="placeholder">
              <p>Upload a photo of a dish to see its nutrition here.</p>
              <p className="muted">Recognizes 101 dishes, from pad thai to tiramisu.</p>
            </div>
          )}
        </div>
      </main>

      <footer className="site-footer">
        Food-101 image classifier · FastAPI · MySQL · React
      </footer>
    </div>
  );
}
