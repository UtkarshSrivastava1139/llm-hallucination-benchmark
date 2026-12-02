(async function () {
  const temperature = document.getElementById("default-temperature");
  const repetitions = document.getElementById("default-repetitions");
  if (temperature && repetitions) {
    temperature.value = localStorage.getItem("llmtrust.defaultTemperature") || "0";
    repetitions.value = localStorage.getItem("llmtrust.defaultRepetitions") || "1";
    temperature.addEventListener("change", () => localStorage.setItem("llmtrust.defaultTemperature", temperature.value));
    repetitions.addEventListener("change", () => localStorage.setItem("llmtrust.defaultRepetitions", repetitions.value));
  }
  const target = document.getElementById("settings-providers");
  try {
    const data = await LLMTrust.get("/api/models/providers");
    target.innerHTML = data.providers.map(provider => `
      <div class="model-row"><div><strong>${LLMTrust.escapeHtml(provider.name)}</strong><div class="text-muted">${provider.requires_api_key ? "API key provider" : "Local or optional-key provider"}</div></div>
      <span class="badge ${provider.configured ? "badge-success" : "badge-warning"}">${provider.configured ? "Configured" : "Not configured"}</span></div>`).join("");
  } catch (error) {
    LLMTrust.renderError(target, error);
  }
  if (window.lucide) window.lucide.createIcons();
})();
