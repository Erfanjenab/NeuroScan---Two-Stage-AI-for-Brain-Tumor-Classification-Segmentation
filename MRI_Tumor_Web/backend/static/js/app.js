const fileInput = document.getElementById("fileInput");
const dropZone = document.getElementById("dropZone");
const uploadPrompt = document.getElementById("uploadPrompt");
const previewWrap = document.getElementById("previewWrap");
const previewImage = document.getElementById("previewImage");
const fileName = document.getElementById("fileName");
const fileSize = document.getElementById("fileSize");
const predictButton = document.getElementById("predictButton");
const loadingPanel = document.getElementById("loadingPanel");
const errorMessage = document.getElementById("errorMessage");
const resultsSection = document.getElementById("resultsSection");

let selectedFile = null;
let previewUrl = null;

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function setFile(file) {
  if (!file) return;
  const allowed = ["image/jpeg", "image/png", "image/webp", "image/bmp"];
  if (!allowed.includes(file.type)) {
    showError("Please choose a PNG, JPG, WEBP, or BMP image.");
    return;
  }
  if (file.size > 12 * 1024 * 1024) {
    showError("The selected image is larger than 12 MB.");
    return;
  }
  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  previewImage.src = previewUrl;
  fileName.textContent = file.name;
  fileSize.textContent = formatBytes(file.size);
  uploadPrompt.classList.add("hidden");
  previewWrap.classList.remove("hidden");
  predictButton.disabled = false;
  errorMessage.classList.add("hidden");
  resultsSection.classList.add("hidden");
}

function clearFile() {
  selectedFile = null;
  fileInput.value = "";
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  previewImage.removeAttribute("src");
  previewWrap.classList.add("hidden");
  uploadPrompt.classList.remove("hidden");
  predictButton.disabled = true;
}

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.classList.remove("hidden");
}

dropZone.addEventListener("click", (event) => {
  if (event.target.closest("#removeFile")) return;
  fileInput.click();
});
dropZone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});
fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
document.getElementById("removeFile").addEventListener("click", (event) => {
  event.stopPropagation();
  clearFile();
});
["dragenter", "dragover"].forEach(type => dropZone.addEventListener(type, event => {
  event.preventDefault();
  dropZone.classList.add("dragover");
}));
["dragleave", "drop"].forEach(type => dropZone.addEventListener(type, event => {
  event.preventDefault();
  dropZone.classList.remove("dragover");
}));
dropZone.addEventListener("drop", event => setFile(event.dataTransfer.files[0]));

function setTime(elementId, value) {
  document.getElementById(elementId).textContent =
    value == null ? "Not run" : `${Number(value).toFixed(1)} ms`;
}

function renderResults(data) {
  document.getElementById("predictedClass").textContent = data.predicted_class;
  const percent = data.confidence * 100;
  document.getElementById("confidenceValue").textContent = `${percent.toFixed(2)}%`;
  document.getElementById("confidenceBar").style.width = `${Math.max(0, Math.min(100, percent))}%`;

  const isNoTumor = data.predicted_class === "notumor";
  document.getElementById("resultDescription").textContent = isNoTumor
    ? "The classifier predicted that no tumor is present."
    : "The classifier identified a tumor category. Review the segmentation overlay below.";

  document.getElementById("originalResultImage").src = previewUrl;
  const imageResults = document.getElementById("imageResults");
  const segmentationCard = document.getElementById("segmentationCard");
  const noSegmentation = document.getElementById("noSegmentation");
  const segmentationMetric = document.getElementById("segmentationMetric");

  if (data.segmentation_performed && data.segmentation_image_url) {
    imageResults.classList.remove("hidden");
    segmentationCard.classList.remove("hidden");
    noSegmentation.classList.add("hidden");
    document.getElementById("segmentationImage").src =
      `${data.segmentation_image_url}?t=${Date.now()}`;
    segmentationMetric.classList.remove("hidden");
    setTime("segmentationTime", data.segmentation_time_ms);
  } else {
    imageResults.classList.add("hidden");
    noSegmentation.classList.remove("hidden");
    segmentationMetric.classList.add("hidden");
  }

  setTime("classificationTime", data.classification_time_ms);
  setTime("totalTime", data.total_time_ms);
  resultsSection.classList.remove("hidden");
  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

predictButton.addEventListener("click", async () => {
  if (!selectedFile) return;
  errorMessage.classList.add("hidden");
  resultsSection.classList.add("hidden");
  loadingPanel.classList.remove("hidden");
  predictButton.disabled = true;

  const formData = new FormData();
  formData.append("image", selectedFile);

  try {
    const response = await fetch("/api/predict", { method: "POST", body: formData });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Something went wrong.");
    renderResults(data);
  } catch (error) {
    showError(error.message || "Could not connect to the prediction server.");
  } finally {
    loadingPanel.classList.add("hidden");
    predictButton.disabled = !selectedFile;
  }
});

document.getElementById("resetButton").addEventListener("click", () => {
  clearFile();
  resultsSection.classList.add("hidden");
  errorMessage.classList.add("hidden");
  window.scrollTo({ top: 0, behavior: "smooth" });
});
