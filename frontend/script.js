"use strict";

const MAX_UPLOAD_BYTES = 16 * 1024 * 1024;
const allowedTypes = new Set(["image/png", "image/jpeg"]);
const form = document.querySelector("#analyzeForm");
const imageInput = document.querySelector("#imageInput");
const dropZone = document.querySelector("#dropZone");
const uploadPrompt = document.querySelector("#uploadPrompt");
const previewWrap = document.querySelector("#previewWrap");
const previewImage = document.querySelector("#previewImage");
const fileName = document.querySelector("#fileName");
const analyzeButton = document.querySelector("#analyzeButton");
const clearButton = document.querySelector("#clearButton");
const formStatus = document.querySelector("#formStatus");
const resultsSection = document.querySelector("#results");
const gradeNumber = document.querySelector("#predictedGrade");
const stageName = document.querySelector("#stageName");
const confidenceValue = document.querySelector("#confidenceValue");
const confidenceBar = document.querySelector("#confidenceBar");
const probabilityList = document.querySelector("#probabilityList");
const gradcamImage = document.querySelector("#gradcamImage");
const gradcamLayer = document.querySelector("#gradcamLayer");
const downloadReportButton = document.querySelector("#downloadReportButton");

let selectedFile = null;
let previewUrl = null;
let reportPdfBase64 = null;
let reportFilename = "netra-ai-screening-report.pdf";

function setStatus(message, kind = "") {
  formStatus.textContent = message;
  formStatus.className = `form-status ${kind}`.trim();
}

function clearResults() {
  resultsSection.hidden = true;
  probabilityList.replaceChildren();
  gradcamImage.removeAttribute("src");
  downloadReportButton.disabled = true;
  reportPdfBase64 = null;
}

function selectFile(file) {
  if (!file) return;

  const extension = file.name.split(".").pop()?.toLowerCase();
  const supportedExtension = extension === "png" || extension === "jpg" || extension === "jpeg";
  if ((file.type && !allowedTypes.has(file.type)) || (!file.type && !supportedExtension)) {
    clearSelection();
    setStatus("Choose a PNG or JPEG image.", "error");
    return;
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    clearSelection();
    setStatus("The image is larger than the 16 MB upload limit.", "error");
    return;
  }

  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  previewImage.src = previewUrl;
  previewWrap.hidden = false;
  uploadPrompt.hidden = true;
  fileName.textContent = file.name;
  analyzeButton.disabled = false;
  clearButton.disabled = false;
  setStatus("Image ready to analyze.", "success");
  clearResults();
}

function clearSelection() {
  selectedFile = null;
  imageInput.value = "";
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
  previewImage.removeAttribute("src");
  previewWrap.hidden = true;
  uploadPrompt.hidden = false;
  fileName.textContent = "";
  analyzeButton.disabled = true;
  clearButton.disabled = true;
  setStatus("");
  clearResults();
}

function validatePrediction(result) {
  if (!Number.isInteger(result.predicted_grade) || result.predicted_grade < 0 || result.predicted_grade > 4) {
    throw new Error("The API returned an invalid predicted grade.");
  }
  if (
    typeof result.stage_name !== "string"
    || !Number.isFinite(result.confidence)
    || result.confidence < 0
    || result.confidence > 1
  ) {
    throw new Error("The API returned an incomplete prediction.");
  }
  if (!Array.isArray(result.class_probabilities) || result.class_probabilities.length !== 5) {
    throw new Error("The API did not return probabilities for all five grades.");
  }
  result.class_probabilities.forEach((item, index) => {
    if (
      item.grade !== index
      || typeof item.stage_name !== "string"
      || !Number.isFinite(item.probability)
      || item.probability < 0
      || item.probability > 1
    ) {
      throw new Error("The API returned an invalid or misordered class probability.");
    }
  });
  if (!result.gradcam?.comparison_png_base64) {
    throw new Error("The API did not return a Grad-CAM comparison image.");
  }
  if (typeof result.report_pdf_base64 !== "string" || !result.report_pdf_base64) {
    throw new Error("The API did not return the downloadable PDF report.");
  }
}

function renderPrediction(result) {
  validatePrediction(result);

  gradeNumber.textContent = String(result.predicted_grade);
  stageName.textContent = result.stage_name;
  confidenceValue.textContent = new Intl.NumberFormat(undefined, {
    style: "percent",
    maximumFractionDigits: 1,
  }).format(result.confidence);
  confidenceBar.style.width = `${result.confidence * 100}%`;
  probabilityList.replaceChildren();

  for (const item of result.class_probabilities) {
    const row = document.createElement("div");
    row.className = "probability-row";
    if (item.grade === result.predicted_grade) row.classList.add("is-predicted");

    const label = document.createElement("span");
    label.className = "probability-name";
    label.textContent = `${item.grade} · ${item.stage_name}`;

    const track = document.createElement("span");
    track.className = "probability-track";
    track.setAttribute("aria-hidden", "true");
    const bar = document.createElement("span");
    bar.style.width = `${item.probability * 100}%`;
    track.append(bar);

    const value = document.createElement("span");
    value.className = "probability-value";
    value.textContent = new Intl.NumberFormat(undefined, {
      style: "percent",
      maximumFractionDigits: 1,
    }).format(item.probability);

    row.append(label, track, value);
    probabilityList.append(row);
  }

  gradcamImage.src = `data:image/png;base64,${result.gradcam.comparison_png_base64}`;
  gradcamLayer.textContent = `Layer: ${result.gradcam.target_layer}`;
  reportPdfBase64 = result.report_pdf_base64;
  reportFilename = result.report_filename || "netra-ai-screening-report.pdf";
  downloadReportButton.disabled = false;
  resultsSection.hidden = false;
  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

imageInput.addEventListener("change", (event) => {
  selectFile(event.currentTarget.files?.[0]);
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("drag-over");
  selectFile(event.dataTransfer?.files?.[0]);
});

clearButton.addEventListener("click", clearSelection);

downloadReportButton.addEventListener("click", () => {
  if (!reportPdfBase64) {
    setStatus("Run an analysis before downloading a report.", "error");
    return;
  }
  try {
    const bytes = Uint8Array.from(atob(reportPdfBase64), (character) => character.charCodeAt(0));
    const reportBlob = new Blob([bytes], { type: "application/pdf" });
    const reportUrl = URL.createObjectURL(reportBlob);
    const downloadLink = document.createElement("a");
    downloadLink.href = reportUrl;
    downloadLink.download = reportFilename;
    document.body.append(downloadLink);
    downloadLink.click();
    downloadLink.remove();
    window.setTimeout(() => URL.revokeObjectURL(reportUrl), 1000);
    setStatus("The PDF screening report was downloaded.", "success");
  } catch (error) {
    setStatus(error instanceof Error ? `Report download failed: ${error.message}` : "Report download failed.", "error");
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!selectedFile) {
    setStatus("Choose a retinal image before starting the analysis.", "error");
    return;
  }

  const body = new FormData();
  body.append("image", selectedFile);
  analyzeButton.disabled = true;
  clearButton.disabled = true;
  setStatus("Analyzing image and preparing the explanation…");

  try {
    const response = await fetch("/api/predict", { method: "POST", body });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || `Analysis failed with status ${response.status}.`);
    }
    renderPrediction(result);
    setStatus("Analysis complete. Review the result with a qualified clinician.", "success");
  } catch (error) {
    setStatus(error instanceof Error ? error.message : "Analysis failed. Please try again.", "error");
  } finally {
    analyzeButton.disabled = !selectedFile;
    clearButton.disabled = !selectedFile;
  }
});
