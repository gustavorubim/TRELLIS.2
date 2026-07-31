const fileInput = document.querySelector("#file-input");
const dropzone = document.querySelector("#dropzone");
const dropPrompt = document.querySelector("#drop-prompt");
const imagePreview = document.querySelector("#image-preview");
const replaceButton = document.querySelector("#replace-button");
const processButton = document.querySelector("#process-button");
const inputMessage = document.querySelector("#input-message");
const seedInput = document.querySelector("#seed");
const stepsInput = document.querySelector("#steps");
const viewer = document.querySelector("#model-viewer");
const viewerEmpty = document.querySelector("#viewer-empty");
const resultBadge = document.querySelector("#result-badge");
const stageLabel = document.querySelector("#stage-label");
const stageMessage = document.querySelector("#stage-message");
const progressValue = document.querySelector("#progress-value");
const progressBar = document.querySelector("#progress-bar");
const downloadGlb = document.querySelector("#download-glb");
const downloadStl = document.querySelector("#download-stl");
const meshStats = document.querySelector("#mesh-stats");
const stageItems = [...document.querySelectorAll("#stage-list li")];

const stageOrder = ["preparing", "loading", "generating", "exporting_glb", "exporting_stl", "complete"];
let selectedFile = null;
let previewUrl = null;
let activeJob = null;
let dragDepth = 0;

function setMessage(message, isError = false) {
  inputMessage.textContent = message;
  inputMessage.classList.toggle("error", isError);
}

function chooseFile(file) {
  if (!file || !["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
    setMessage("Choose a PNG, JPEG, or WebP image.", true);
    return;
  }
  if (file.size > 24 * 1024 * 1024) {
    setMessage("That image is larger than the 24 MB upload limit.", true);
    return;
  }
  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  imagePreview.src = previewUrl;
  imagePreview.hidden = false;
  dropPrompt.hidden = true;
  replaceButton.hidden = false;
  processButton.disabled = false;
  setMessage(`${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} MB`);
}

function openFilePicker(event) {
  if (event.target === replaceButton) return;
  fileInput.click();
}

dropzone.addEventListener("click", openFilePicker);
dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});
replaceButton.addEventListener("click", (event) => {
  event.stopPropagation();
  fileInput.click();
});
fileInput.addEventListener("change", () => chooseFile(fileInput.files[0]));

for (const eventName of ["dragenter", "dragover"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    event.stopPropagation();
    if (eventName === "dragenter") dragDepth += 1;
    dropzone.classList.add("dragging");
  });
}
dropzone.addEventListener("dragleave", (event) => {
  event.preventDefault();
  event.stopPropagation();
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) dropzone.classList.remove("dragging");
});
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  event.stopPropagation();
  dragDepth = 0;
  dropzone.classList.remove("dragging");
  chooseFile(event.dataTransfer?.files?.[0]);
});

document.addEventListener("dragover", (event) => {
  if (event.dataTransfer?.types?.includes("Files")) event.preventDefault();
});
document.addEventListener("drop", (event) => {
  if (event.dataTransfer?.types?.includes("Files")) event.preventDefault();
});

document.querySelectorAll(".sample-button").forEach((button) => {
  button.addEventListener("click", async () => {
    setMessage("Loading sample image…");
    const sample = button.dataset.sample;
    const response = await fetch(`/samples/${sample}.png`);
    if (!response.ok) {
      setMessage("The sample image could not be loaded.", true);
      return;
    }
    const blob = await response.blob();
    chooseFile(new File([blob], `${sample}.png`, { type: "image/png" }));
  });
});

function renderProgress(state) {
  const percent = Math.round((state.progress || 0) * 100);
  stageLabel.textContent = (state.stage || state.status || "ready").replaceAll("_", " ").toUpperCase();
  stageMessage.textContent = state.message || "Processing";
  progressValue.textContent = `${percent}%`;
  progressBar.style.width = `${percent}%`;
  resultBadge.textContent = state.status === "complete" ? "READY" : state.status.toUpperCase();
  resultBadge.className = `result-badge ${state.status}`;

  const activeIndex = stageOrder.indexOf(state.stage);
  stageItems.forEach((item) => {
    const itemIndex = stageOrder.indexOf(item.dataset.stage);
    item.classList.toggle("done", state.status === "complete" || (activeIndex >= 0 && itemIndex < activeIndex));
    item.classList.toggle("active", item.dataset.stage === state.stage);
    item.classList.toggle("error", state.status === "error");
  });
}

function resetOutput() {
  viewer.classList.remove("ready");
  viewer.removeAttribute("src");
  viewerEmpty.hidden = false;
  downloadGlb.classList.add("disabled");
  downloadStl.classList.add("disabled");
  downloadGlb.removeAttribute("href");
  downloadStl.removeAttribute("href");
  meshStats.textContent = "STL stores geometry only; color and PBR textures remain in the GLB.";
}

async function pollJob(jobId) {
  while (activeJob === jobId) {
    const response = await fetch(`/api/jobs/${jobId}`, { cache: "no-store" });
    if (!response.ok) throw new Error("The processing status could not be read.");
    const state = await response.json();
    renderProgress(state);
    if (state.status === "complete") {
      viewer.src = `${state.glb_url}?v=${Date.now()}`;
      viewerEmpty.hidden = true;
      downloadGlb.href = state.glb_url;
      downloadGlb.download = "trellis-model.glb";
      downloadStl.href = state.stl_url;
      downloadStl.download = "trellis-model.stl";
      downloadGlb.classList.remove("disabled");
      downloadStl.classList.remove("disabled");
      downloadGlb.setAttribute("aria-disabled", "false");
      downloadStl.setAttribute("aria-disabled", "false");
      const result = state.result || {};
      meshStats.textContent = `${Number(result.final_vertices || 0).toLocaleString()} vertices · ${Number(result.final_faces || 0).toLocaleString()} faces · STL is geometry-only.`;
      processButton.disabled = false;
      processButton.classList.remove("processing");
      processButton.querySelector(".button-label").textContent = "Process another image";
      processButton.querySelector(".button-arrow").textContent = "→";
      return;
    }
    if (state.status === "error") {
      throw new Error(state.message || "TRELLIS processing failed.");
    }
    await new Promise((resolve) => setTimeout(resolve, 800));
  }
}

viewer.addEventListener("load", () => {
  viewer.classList.add("ready");
  stageMessage.textContent = "Ready — drag to orbit, scroll to zoom, or download the mesh";
});
viewer.addEventListener("error", () => {
  setMessage("The generated GLB could not be displayed, but it may still be downloadable.", true);
});

processButton.addEventListener("click", async () => {
  if (!selectedFile || processButton.disabled) return;
  resetOutput();
  processButton.disabled = true;
  processButton.classList.add("processing");
  processButton.querySelector(".button-label").textContent = "Processing";
  processButton.querySelector(".button-arrow").textContent = "◌";
  renderProgress({ status: "queued", stage: "queued", progress: 0, message: "Sending the image to the GPU queue" });
  setMessage("Keep this page open; the first run also loads the model checkpoint.");
  try {
    const response = await fetch("/api/jobs", {
      method: "POST",
      headers: {
        "Content-Type": selectedFile.type,
        "X-Filename": encodeURIComponent(selectedFile.name),
        "X-Trellis-Seed": seedInput.value,
        "X-Trellis-Steps": stepsInput.value,
      },
      body: selectedFile,
    });
    const state = await response.json();
    if (!response.ok) throw new Error(state.error || "The image could not be queued.");
    activeJob = state.id;
    await pollJob(activeJob);
  } catch (error) {
    renderProgress({ status: "error", stage: "error", progress: 0, message: error.message });
    setMessage(error.message, true);
    processButton.disabled = false;
    processButton.classList.remove("processing");
    processButton.querySelector(".button-label").textContent = "Try again";
    processButton.querySelector(".button-arrow").textContent = "→";
  }
});
