import { useRef, useState } from "react";

const ACCEPTED = ["image/jpeg", "image/png", "image/webp"];

export default function UploadZone({ onFile, busy, previewUrl }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [localError, setLocalError] = useState("");

  function handleFiles(files) {
    const file = files?.[0];
    if (!file) return;
    if (!ACCEPTED.includes(file.type)) {
      setLocalError("Choose a JPEG, PNG or WebP photo.");
      return;
    }
    setLocalError("");
    onFile(file);
  }

  return (
    <div>
      <label
        className={`upload ${dragging ? "upload--drag" : ""} ${previewUrl ? "upload--has-image" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          handleFiles(e.dataTransfer.files);
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPTED.join(",")}
          aria-label="Upload a food photo"
          disabled={busy}
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = "";
          }}
        />
        {previewUrl ? (
          <img src={previewUrl} alt="Your food photo" className="upload__preview" />
        ) : (
          <span className="upload__prompt">
            <strong>Drop a food photo here</strong>
            <span>or click to choose one · JPEG, PNG or WebP</span>
          </span>
        )}
        {busy && <span className="upload__busy">Analyzing…</span>}
      </label>
      {previewUrl && !busy && (
        <button type="button" className="link-button" onClick={() => inputRef.current?.click()}>
          Try another photo
        </button>
      )}
      {localError && (
        <p className="error" role="alert">
          {localError}
        </p>
      )}
    </div>
  );
}
