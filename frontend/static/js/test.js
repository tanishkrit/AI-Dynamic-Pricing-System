async function api(url, opts) {
    const res = await fetch(url, opts);
    return res.json();
}

const factorKeys = [
    "time_of_day",
    "day_type",
    "historical_demand",
    "inventory_level",
    "freshness",
    "procurement_cost",
    "supplier_availability",
    "weather",
];

let labels = {
    time_of_day: { 0: "Morning", 1: "Afternoon", 2: "Evening", 3: "Night" },
    day_type: { 0: "Weekday", 1: "Weekend" },
    weather: { 0: "Clear", 1: "Rainy", 2: "Hot", 3: "Cold" },
};

function setStatus(message) {
    const status = document.getElementById("save-status");
    if (status) status.textContent = message;
}

function updateDisplay(id) {
    const input = document.getElementById(id);
    const valueEl = document.getElementById(`${id}_value`);
    if (!input || !valueEl) return;

    if (id === "time_of_day") {
        valueEl.textContent = labels.time_of_day[input.value] || input.value;
        return;
    }
    if (id === "day_type") {
        valueEl.textContent = labels.day_type[input.value] || input.value;
        return;
    }
    if (id === "weather") {
        valueEl.textContent = labels.weather[input.value] || input.value;
        return;
    }

    valueEl.textContent = Number(input.value).toFixed(2);
}

function bindFactorInputs() {
    factorKeys.forEach((id) => {
        const input = document.getElementById(id);
        if (!input) return;
        input.addEventListener("input", () => updateDisplay(id));
        input.addEventListener("change", () => updateDisplay(id));
        updateDisplay(id);
    });
}

function getCurrentPayload() {
    return {
        time_of_day: Number(document.getElementById("time_of_day").value),
        day_type: Number(document.getElementById("day_type").value),
        historical_demand: Number(document.getElementById("historical_demand").value),
        inventory_level: Number(document.getElementById("inventory_level").value),
        freshness: Number(document.getElementById("freshness").value),
        procurement_cost: Number(document.getElementById("procurement_cost").value),
        supplier_availability: Number(document.getElementById("supplier_availability").value),
        weather: Number(document.getElementById("weather").value),
    };
}

function setInputsFromFactors(factors) {
    factorKeys.forEach((key) => {
        const input = document.getElementById(key);
        if (!input || !(key in factors)) return;
        input.value = factors[key];
        updateDisplay(key);
    });
}

async function reloadFactors() {
    setStatus("Loading...");
    try {
        const response = await api("/api/test-factors");
        if (response.labels) {
            labels.time_of_day = response.labels.time_of_day || labels.time_of_day;
            labels.day_type = response.labels.day_type || labels.day_type;
            labels.weather = response.labels.weather || labels.weather;
        }
        if (response.factors) {
            setInputsFromFactors(response.factors);
        }
        setStatus("Loaded");
    } catch (err) {
        setStatus("Load failed");
    }
}

async function applyFactors() {
    setStatus("Saving...");
    try {
        const response = await api("/api/test-factors", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(getCurrentPayload()),
        });
        if (response.factors) {
            setInputsFromFactors(response.factors);
        }
        setStatus("Applied");
    } catch (err) {
        setStatus("Save failed");
    }
}

async function resetFactors() {
    setStatus("Resetting...");
    try {
        const response = await api("/api/test-factors", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ reset: true }),
        });
        if (response.factors) {
            setInputsFromFactors(response.factors);
        }
        setStatus("Reset");
    } catch (err) {
        setStatus("Reset failed");
    }
}

bindFactorInputs();
reloadFactors();
