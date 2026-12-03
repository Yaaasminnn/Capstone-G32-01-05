// ElectriCities Peak kW Demand per Home by Square Footage & Heating Type
const HOME_DEMAND_TABLE = {
  1200: { electric: { summer: 13, winter: 15 }, gas: { summer: 8, winter: 8 } },
  1500: { electric: { summer: 15, winter: 18 }, gas: { summer: 10, winter: 10 } },
  1800: { electric: { summer: 16, winter: 20 }, gas: { summer: 11, winter: 11 } },
  2400: { electric: { summer: 18, winter: 21 }, gas: { summer: 12, winter: 11 } },
  3000: { electric: { summer: 21, winter: 26 }, gas: { summer: 14, winter: 11 } }
};

// ElectriCities Coincidence Factor Table (Index = number of customers)
const COINCIDENCE_FACTORS = {
  1: 1.00, 2: 0.85, 3: 0.74, 4: 0.66, 5: 0.61,
  6: 0.57, 7: 0.54, 8: 0.52, 9: 0.50, 10: 0.49,
  11: 0.47, 12: 0.46, 13: 0.45, 14: 0.43, 15: 0.42,
  16: 0.41, 17: 0.39, 18: 0.38, 19: 0.38, 20: 0.37
};

// Standard Single-Phase Residential Transformers & Max Loading Limits (140% Summer / 160% Winter)
const TRANSFORMER_RATINGS = [
  { size: 10, summerMax: 14, winterMax: 16 },
  { size: 15, summerMax: 21, winterMax: 24 },
  { size: 25, summerMax: 35, winterMax: 40 },
  { size: 37.5, summerMax: 53, winterMax: 60 },
  { size: 50, summerMax: 70, winterMax: 80 },
  { size: 75, summerMax: 105, winterMax: 120 },
  { size: 100, summerMax: 140, winterMax: 160 },
  { size: 167, summerMax: 234, winterMax: 267 }
];

function getCoincidenceFactor(customers) {
  if (customers <= 1) return 1.00;
  if (customers >= 20) return 0.37;
  return COINCIDENCE_FACTORS[customers];
}

function calculateTransformer() {
  const numHomes = Math.max(1, parseInt(document.getElementById("numHomes").value, 10) || 1);
  const homeSize = document.getElementById("homeSize").value;
  const heatType = document.getElementById("heatType").value;
  const numEvs = Math.max(0, parseInt(document.getElementById("numEvs").value, 10) || 0);
  const evKw = Math.max(0, parseFloat(document.getElementById("evKw").value) || 0);
  const evCfMode = document.getElementById("evCfMode").value;
  const customEvCf = Math.min(100, Math.max(1, parseFloat(document.getElementById("customEvCf").value) || 100)) / 100;

  let pf = parseFloat(document.getElementById("powerFactor").value);
  if (isNaN(pf) || pf <= 0 || pf > 1) pf = 0.95; // Default

  // Toggle custom EV coincidence factor input
  document.getElementById("customEvCfGroup").style.display = evCfMode === "custom" ? "block" : "none";

  // 1. Base home peak demand (kW)
  const unitDemand = HOME_DEMAND_TABLE[homeSize][heatType];
  const connectedHomeSummerKw = numHomes * unitDemand.summer;
  const connectedHomeWinterKw = numHomes * unitDemand.winter;

  // 2. Connected EV demand (kW)
  const connectedEvKw = numEvs * evKw;

  // 3. Apply Coincidence Factors
  const homeCf = getCoincidenceFactor(numHomes);
  const evCf = evCfMode === "table" ? homeCf : customEvCf;

  const coincidentSummerKw = (connectedHomeSummerKw * homeCf) + (connectedEvKw * evCf);
  const coincidentWinterKw = (connectedHomeWinterKw * homeCf) + (connectedEvKw * evCf);

  // 4. Convert kW to kVA using Power Factor
  const summerKva = coincidentSummerKw / pf;
  const winterKva = coincidentWinterKw / pf;

  // 5. Select smallest transformer meeting both Summer (140%) and Winter (160%) limits
  let selected = null;
  for (const tx of TRANSFORMER_RATINGS) {
    if (summerKva <= tx.summerMax && winterKva <= tx.winterMax) {
      selected = tx;
      break;
    }
  }

  // Fallback if load exceeds a single 167 kVA transformer
  const exceedsMax = !selected;
  if (exceedsMax) {
    selected = TRANSFORMER_RATINGS[TRANSFORMER_RATINGS.length - 1];
  }

  // 6. Determine governing season
  const summerRatio = summerKva / selected.summerMax;
  const winterRatio = winterKva / selected.winterMax;
  const isWinterGoverning = winterRatio >= summerRatio;

  // Update UI
  document.getElementById("recTransformer").textContent = exceedsMax
    ? `> 167 kVA (Split Load)`
    : `${selected.size} kVA`;

  document.getElementById("governingSeason").textContent = exceedsMax
    ? `Load exceeds single 167 kVA unit limit — divide subdivision into smaller transformer banks`
    : isWinterGoverning
      ? `Governed by Winter Peak Loading (160% Max Rating)`
      : `Governed by Summer Peak Loading (140% Max Rating)`;

  document.getElementById("outCf").textContent = evCfMode === "table"
    ? `${homeCf.toFixed(2)} (${Math.round(homeCf * 100)}%)`
    : `Homes: ${homeCf.toFixed(2)} | EVs: ${evCf.toFixed(2)}`;

  document.getElementById("outGovKva").textContent = `${Math.max(summerKva, winterKva).toFixed(1)} kVA`;
  document.getElementById("outSummer").textContent = `${coincidentSummerKw.toFixed(1)} kW / ${summerKva.toFixed(1)} kVA`;
  document.getElementById("outWinter").textContent = `${coincidentWinterKw.toFixed(1)} kW / ${winterKva.toFixed(1)} kVA`;

  // Update Utilization Bars
  const sumPct = Math.round(summerRatio * 1000) / 10;
  const winPct = Math.round(winterRatio * 1000) / 10;

  document.getElementById("sumCap").textContent = selected.summerMax.toFixed(1);
  document.getElementById("winCap").textContent = selected.winterMax.toFixed(1);
  document.getElementById("sumPct").textContent = `${sumPct}%`;
  document.getElementById("winPct").textContent = `${winPct}%`;

  updateBar("sumBar", sumPct);
  updateBar("winBar", winPct);

  // Update Breakdown List
  document.getElementById("breakdownText").innerHTML = `
    <ul>
      <li><strong>Connected Home Load:</strong> ${numHomes} homes &times; ${unitDemand.summer} kW (Summer) / ${unitDemand.winter} kW (Winter) = <strong>${connectedHomeSummerKw.toFixed(1)} kW</strong> Summer, <strong>${connectedHomeWinterKw.toFixed(1)} kW</strong> Winter.</li>
      <li><strong>Connected EV Load:</strong> ${numEvs} EVs &times; ${evKw.toFixed(1)} kW = <strong>${connectedEvKw.toFixed(1)} kW</strong>.</li>
      <li><strong>Coincident Peak kW:</strong> Summer = (${connectedHomeSummerKw.toFixed(1)} &times; ${homeCf.toFixed(2)}) + (${connectedEvKw.toFixed(1)} &times; ${evCf.toFixed(2)}) = <strong>${coincidentSummerKw.toFixed(1)} kW</strong>; Winter = (${connectedHomeWinterKw.toFixed(1)} &times; ${homeCf.toFixed(2)}) + (${connectedEvKw.toFixed(1)} &times; ${evCf.toFixed(2)}) = <strong>${coincidentWinterKw.toFixed(1)} kW</strong>.</li>
      <li><strong>Apparent Power (at ${pf.toFixed(2)} PF):</strong> Summer = <strong>${summerKva.toFixed(1)} kVA</strong> (Limit: ${selected.summerMax} kVA); Winter = <strong>${winterKva.toFixed(1)} kVA</strong> (Limit: ${selected.winterMax} kVA).</li>
    </ul>
  `;
}

function updateBar(id, pct) {
  const bar = document.getElementById(id);
  bar.style.width = `${Math.min(100, pct)}%`;
  bar.classList.remove("warn", "danger");
  if (pct > 100) {
    bar.classList.add("danger");
  } else if (pct > 85) {
    bar.classList.add("warn");
  }
}

// Event Listeners
document.addEventListener("DOMContentLoaded", () => {
  const inputs = ["numHomes", "homeSize", "heatType", "numEvs", "evKw", "evCfMode", "customEvCf", "powerFactor"];
  inputs.forEach((id) => {
    document.getElementById(id).addEventListener("input", calculateTransformer);
    document.getElementById(id).addEventListener("change", calculateTransformer);
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("evKw").value = btn.getAttribute("data-kw");
      calculateTransformer();
    });
  });

  calculateTransformer();
});