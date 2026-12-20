const form = document.querySelector("#upload-form");
const fileInput = document.querySelector("#file-input");
const preview = document.querySelector("#preview");
const submitButton = document.querySelector("#submit-button");
const errorMessage = document.querySelector("#upload-error");
const statusMessage = document.querySelector("#upload-status");
const results = document.querySelector("#results");
const predictions = document.querySelector("#predictions");
const dropAreaText = document.querySelector("#drop-area-text");

let previewUrl;
let activeRequest;

function showError(message) {
	errorMessage.textContent = message;
	errorMessage.hidden = !message;
}

function clearResults() {
	results.hidden = true;
	predictions.replaceChildren();
	showError("");
}

function setLoading(loading) {
	submitButton.disabled = loading;
	statusMessage.textContent = loading ? "判定中…" : "";
}

function updatePreview() {
	if (previewUrl) {
		URL.revokeObjectURL(previewUrl);
		previewUrl = undefined;
	}

	const file = fileInput.files[0];
	preview.hidden = true;
	dropAreaText.hidden = false;
	preview.removeAttribute("src");
	if (file && ["image/png", "image/jpeg"].includes(file.type)) {
		previewUrl = URL.createObjectURL(file);
		preview.src = previewUrl;
		preview.hidden = false;
		dropAreaText.hidden = true;
	}
}

fileInput.addEventListener("change", () => {
	activeRequest?.abort();
	activeRequest = undefined;
	setLoading(false);
	clearResults();
	updatePreview();
});

preview.addEventListener("error", () => {
	preview.hidden = true;
	dropAreaText.hidden = false;
});

form.addEventListener("submit", async (event) => {
	event.preventDefault();
	if (activeRequest || !fileInput.files.length) return;

	const controller = new AbortController();
	activeRequest = controller;
	clearResults();
	setLoading(true);

	try {
		const response = await fetch(form.action, {
			method: "POST",
			body: new FormData(form),
			headers: { Accept: "application/json" },
			signal: controller.signal,
		});
		const result = response.headers
			.get("content-type")
			?.includes("application/json")
			? await response.json()
			: null;
		if (activeRequest !== controller) return;

		if (!response.ok || !Array.isArray(result?.predictions)) {
			showError(
				result?.error || "画像の判定に失敗しました。もう一度お試しください。",
			);
			return;
		}

		for (const prediction of result.predictions) {
			const item = document.createElement("li");
			const label = document.createElement("strong");
			const score = document.createElement("span");
			label.textContent = prediction.label;
			score.textContent = `${prediction.probability.toFixed(1)}%`;
			item.append(label, score);
			predictions.append(item);
		}
		results.hidden = false;
	} catch {
		if (activeRequest === controller) {
			showError("画像の判定に失敗しました。もう一度お試しください。");
		}
	} finally {
		if (activeRequest === controller) {
			activeRequest = undefined;
			setLoading(false);
		}
	}
});

window.addEventListener("pagehide", () => {
	activeRequest?.abort();
	activeRequest = undefined;
	setLoading(false);
	if (previewUrl) {
		URL.revokeObjectURL(previewUrl);
		previewUrl = undefined;
	}
});

window.addEventListener("pageshow", updatePreview);
