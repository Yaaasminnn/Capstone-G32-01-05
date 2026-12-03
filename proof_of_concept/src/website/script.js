// Trained PyTorch CoincidenceNet Weights (exported from train_model.py / coincidence_model.pt)
// Architecture: Linear(5 -> 32) -> ReLU -> Linear(32 -> 16) -> ReLU -> Linear(16 -> 2) -> Sigmoid
let PYTORCH_MODEL = {
  "mean": [
    13.218333,
    2179.446045,
    0.203979,
    5.373167,
    5.565239
  ],
  "std": [
    7.237809,
    366.594574,
    0.139318,
    4.354204,
    3.154147
  ],
  "layers": [
    {
      "weight": [
        [
          -0.743565,
          -0.184579,
          -0.089829,
          0.295296,
          -0.052675
        ],
        [
          -0.459815,
          -0.244673,
          0.318655,
          -0.349062,
          -0.009072
        ],
        [
          0.163037,
          -0.182285,
          -0.26014,
          0.335278,
          0.178641
        ],
        [
          -0.684308,
          0.034432,
          0.02782,
          -0.054674,
          0.009539
        ],
        [
          0.357373,
          -0.073304,
          -0.186597,
          -0.043976,
          -0.259021
        ],
        [
          0.203998,
          -0.329756,
          -0.035012,
          -0.08522,
          -0.316472
        ],
        [
          -0.048557,
          -0.016037,
          -0.13153,
          -0.075463,
          0.392219
        ],
        [
          0.016574,
          -0.141778,
          0.024374,
          -0.734441,
          0.112286
        ],
        [
          -0.717216,
          -0.140192,
          -0.058817,
          0.075795,
          -0.029497
        ],
        [
          -0.034208,
          -0.089356,
          -0.166323,
          -0.496404,
          -0.120958
        ],
        [
          -0.053838,
          0.109436,
          0.010203,
          0.487096,
          0.073592
        ],
        [
          -0.266877,
          0.278285,
          0.344253,
          0.158316,
          0.304306
        ],
        [
          0.097085,
          0.11155,
          0.215371,
          -0.448034,
          -0.248452
        ],
        [
          -0.441575,
          0.289423,
          0.335295,
          -0.24056,
          -0.361394
        ],
        [
          -0.108078,
          0.08026,
          0.394841,
          -0.174818,
          -0.093676
        ],
        [
          0.380618,
          0.155497,
          -0.026315,
          -0.625886,
          0.193755
        ],
        [
          -0.211375,
          0.220415,
          -0.1375,
          -0.482389,
          -0.190528
        ],
        [
          -0.566085,
          0.020882,
          -0.064817,
          -0.501517,
          0.38238
        ],
        [
          0.055267,
          -0.006239,
          -0.055199,
          -0.737405,
          -0.180816
        ],
        [
          -0.069216,
          -0.495926,
          0.168534,
          0.168027,
          0.052837
        ],
        [
          -0.640928,
          0.02294,
          -0.285063,
          0.036294,
          -0.058756
        ],
        [
          0.495367,
          -0.00417,
          0.154051,
          0.244053,
          -0.173505
        ],
        [
          0.075607,
          0.152921,
          0.295063,
          -0.195999,
          -0.043109
        ],
        [
          0.161334,
          -0.636732,
          -0.2714,
          0.302163,
          -0.002165
        ],
        [
          -0.03612,
          -0.219883,
          -0.1648,
          -0.110015,
          -0.501594
        ],
        [
          -0.438524,
          -0.256045,
          0.080351,
          -0.258444,
          -0.393065
        ],
        [
          0.137424,
          -0.048179,
          -0.020152,
          0.155425,
          -0.280208
        ],
        [
          -0.173521,
          0.001609,
          -0.208529,
          -0.286888,
          -0.23666
        ],
        [
          -0.410721,
          0.167332,
          -0.31222,
          -0.43466,
          -0.006547
        ],
        [
          -0.316182,
          0.051303,
          0.004182,
          0.373942,
          -0.357237
        ],
        [
          0.114829,
          0.043744,
          0.052578,
          -0.450315,
          0.376911
        ],
        [
          -0.354934,
          0.279061,
          0.204636,
          -0.015901,
          0.320636
        ]
      ],
      "bias": [
        -0.030585,
        0.146492,
        0.263637,
        -0.865712,
        0.346884,
        0.583984,
        0.220112,
        -0.050444,
        -0.627486,
        -0.075081,
        0.64696,
        -0.344417,
        0.172429,
        -0.140318,
        0.274611,
        0.66656,
        0.243093,
        -0.345548,
        0.218916,
        0.543431,
        -0.007077,
        -0.085128,
        0.236088,
        -0.178277,
        -0.061587,
        -0.469084,
        0.460617,
        0.694642,
        -0.641334,
        -0.194327,
        0.068253,
        -0.452554
      ]
    },
    {
      "weight": [
        [
          0.120202,
          0.003904,
          0.005306,
          -0.8475,
          -0.072049,
          0.009937,
          0.096336,
          -0.020733,
          -0.197258,
          -0.010471,
          0.09092,
          0.054532,
          -0.050647,
          -0.004548,
          0.031677,
          -0.024949,
          0.101904,
          -0.107359,
          -0.108122,
          0.02553,
          0.068992,
          0.01717,
          0.023907,
          0.03461,
          0.011475,
          0.061836,
          0.040698,
          0.049795,
          -0.076672,
          -0.044751,
          0.010725,
          0.058701
        ],
        [
          0.01527,
          0.162245,
          -0.235184,
          0.714743,
          0.101926,
          -0.065072,
          -0.011511,
          0.232778,
          0.307784,
          0.046515,
          -0.400527,
          -0.057061,
          0.120375,
          0.114826,
          -0.106002,
          0.189592,
          -0.045851,
          0.127928,
          0.276498,
          -0.273944,
          -0.000753,
          0.054828,
          0.104072,
          -0.234939,
          0.161603,
          0.186093,
          -0.106507,
          0.00723,
          0.228385,
          0.162034,
          0.06384,
          0.115448
        ],
        [
          -0.207574,
          0.0436,
          -0.084918,
          -0.442882,
          0.018702,
          -0.014184,
          0.003661,
          0.167047,
          -0.338354,
          0.160486,
          -0.0071,
          -0.24864,
          0.051856,
          -0.084701,
          0.124865,
          0.288351,
          0.086321,
          -0.126722,
          0.230217,
          0.182531,
          -0.002691,
          -0.118923,
          0.072356,
          -0.160117,
          -0.019947,
          -0.06394,
          0.037653,
          0.163273,
          0.006072,
          -0.147311,
          0.128838,
          -0.050265
        ],
        [
          0.033165,
          0.169038,
          -0.095624,
          0.527409,
          -0.012743,
          0.027742,
          -0.043567,
          0.199463,
          0.30863,
          0.158502,
          -0.004546,
          -0.065636,
          0.030414,
          0.01808,
          0.164162,
          0.152233,
          0.103158,
          0.164484,
          0.163945,
          0.017387,
          0.224389,
          -0.140324,
          0.187676,
          -0.246721,
          0.259896,
          0.178383,
          0.121304,
          0.094838,
          0.028647,
          -0.004257,
          -0.052196,
          0.185314
        ],
        [
          0.041211,
          -0.01262,
          -0.044359,
          0.008594,
          -0.01263,
          -0.104761,
          -0.083763,
          0.00591,
          0.008098,
          -0.015456,
          -0.053075,
          -0.035184,
          -0.087216,
          -0.04222,
          0.002983,
          0.087439,
          0.070575,
          0.008699,
          -0.008835,
          0.029268,
          0.07249,
          0.00898,
          -0.012576,
          -0.009854,
          -0.00881,
          -0.006631,
          0.004507,
          -0.096578,
          -0.00643,
          -0.010991,
          -0.032885,
          -0.030157
        ],
        [
          -0.357077,
          0.126534,
          -0.164476,
          -0.349831,
          -0.124234,
          0.058853,
          0.1963,
          0.443708,
          -0.203959,
          0.360624,
          -0.492765,
          -0.205509,
          0.040144,
          0.049628,
          0.146033,
          0.293291,
          0.171799,
          0.348212,
          0.340555,
          -0.110363,
          -0.20009,
          -0.344009,
          -0.10578,
          -0.082193,
          0.216343,
          0.227528,
          -0.171078,
          -0.015261,
          0.238523,
          -0.1241,
          0.282511,
          0.088504
        ],
        [
          -0.053662,
          0.144835,
          -0.139068,
          0.1906,
          0.111262,
          0.178063,
          0.119182,
          0.127321,
          0.030227,
          0.19673,
          -0.093035,
          -0.191401,
          0.101785,
          -0.028826,
          0.036042,
          0.16691,
          0.267216,
          0.120343,
          0.104147,
          0.121583,
          0.020921,
          -0.069945,
          0.013733,
          -0.079143,
          0.084639,
          0.069867,
          0.01207,
          0.132387,
          -0.040171,
          0.098531,
          0.016859,
          0.011282
        ],
        [
          0.113141,
          0.194203,
          -0.253895,
          1.280413,
          -0.332268,
          -0.446396,
          -0.15883,
          0.152985,
          0.603109,
          0.213128,
          -0.614342,
          0.178076,
          -0.121769,
          0.219946,
          -0.140755,
          -0.668563,
          0.091278,
          0.318577,
          -0.098657,
          -0.277575,
          0.252152,
          -0.066,
          -0.123196,
          0.097955,
          -0.081757,
          0.427072,
          -0.253544,
          -0.243004,
          0.350357,
          0.279758,
          -0.036843,
          0.241221
        ],
        [
          -0.240838,
          -0.02528,
          -2.2e-05,
          -0.739797,
          0.092055,
          0.185854,
          -0.05507,
          0.159461,
          -0.317006,
          0.215718,
          -0.141832,
          -0.038704,
          0.005294,
          0.121485,
          -0.048964,
          0.168323,
          0.090706,
          0.049897,
          0.172658,
          0.138052,
          -0.120974,
          -0.189541,
          0.040928,
          -0.002307,
          0.178966,
          -0.03953,
          0.174413,
          0.131833,
          -0.075802,
          -0.021999,
          0.059289,
          -0.082088
        ],
        [
          -0.147145,
          -0.000943,
          0.094816,
          0.065557,
          -0.085638,
          0.158644,
          0.184176,
          0.120104,
          -0.115929,
          0.213236,
          0.10637,
          -0.040464,
          0.012041,
          -0.110104,
          0.210699,
          0.183513,
          0.322784,
          0.153712,
          0.198194,
          0.092163,
          0.065439,
          -0.174934,
          0.1467,
          -0.176711,
          0.109147,
          0.092915,
          0.178605,
          0.022977,
          0.039522,
          -0.058932,
          0.045974,
          -0.002772
        ],
        [
          0.274144,
          -0.051494,
          -0.007569,
          1.033047,
          -0.128897,
          -0.223461,
          -0.039356,
          -0.095897,
          0.535549,
          -0.055476,
          0.104569,
          0.216638,
          -0.049695,
          0.016801,
          0.037734,
          -0.237626,
          -0.03908,
          0.253905,
          -0.129568,
          -0.055874,
          0.032227,
          0.154775,
          -0.043398,
          0.151497,
          0.036932,
          0.234038,
          -0.010316,
          -0.19743,
          0.288718,
          0.185073,
          -0.063705,
          0.068391
        ],
        [
          -0.098727,
          -0.11381,
          -0.004365,
          0.06734,
          0.033397,
          -0.061361,
          -0.167391,
          -0.011928,
          0.007678,
          0.062493,
          -0.075052,
          0.064696,
          0.010503,
          -0.146997,
          -0.006613,
          -0.066841,
          -0.017004,
          -0.073228,
          0.061824,
          0.171427,
          -0.051987,
          0.149942,
          -0.029074,
          0.180095,
          0.163659,
          -0.019733,
          -0.007011,
          -0.037055,
          -0.047338,
          -0.033617,
          -0.120628,
          0.01418
        ],
        [
          0.213372,
          0.17472,
          0.010921,
          0.482045,
          0.000477,
          0.06459,
          0.131795,
          0.207095,
          0.215891,
          0.209581,
          -0.094426,
          -0.001218,
          0.041866,
          0.173933,
          -0.02518,
          0.026201,
          0.254133,
          0.275523,
          0.188042,
          0.170154,
          0.061324,
          -0.304332,
          0.001371,
          -0.077685,
          0.063919,
          0.269217,
          -0.029472,
          0.106665,
          0.035561,
          0.014643,
          0.219064,
          0.003623
        ],
        [
          -0.172262,
          -0.074623,
          0.143682,
          -0.651659,
          0.084381,
          0.062854,
          0.239655,
          0.168473,
          -0.174004,
          0.088098,
          0.1491,
          -0.001914,
          0.12231,
          -0.193661,
          0.050432,
          0.075603,
          0.039961,
          -0.103106,
          0.274185,
          -0.027846,
          -0.2435,
          -0.008325,
          0.133356,
          -0.145196,
          0.080318,
          0.121385,
          0.104217,
          0.034289,
          0.075006,
          -0.033566,
          0.066856,
          -0.003573
        ],
        [
          0.105581,
          0.048895,
          0.133049,
          -0.607055,
          0.130557,
          -0.071053,
          -0.092966,
          0.010327,
          -0.105567,
          -0.022347,
          -0.067667,
          0.063429,
          -0.029538,
          0.021553,
          -0.073306,
          -0.02226,
          -0.163246,
          0.062111,
          0.008148,
          0.211644,
          -0.148707,
          0.104624,
          0.034968,
          0.024919,
          0.202442,
          0.032969,
          0.071589,
          0.096414,
          0.189638,
          0.022504,
          -0.180473,
          0.097316
        ],
        [
          0.031549,
          0.025164,
          -0.055087,
          0.157231,
          0.085834,
          0.054027,
          0.015678,
          -0.002769,
          0.068502,
          0.00744,
          -0.066759,
          0.062347,
          -0.012542,
          0.133395,
          -0.164602,
          -0.212626,
          -0.048716,
          -0.019297,
          -0.178821,
          -0.051918,
          -0.01529,
          -0.029298,
          0.112774,
          0.006563,
          -0.011039,
          -0.020572,
          -0.071166,
          -0.010948,
          0.154149,
          -0.033362,
          0.019625,
          0.214308
        ]
      ],
      "bias": [
        0.219794,
        -0.106942,
        0.104001,
        0.182451,
        0.078573,
        -0.105905,
        0.195967,
        -0.475176,
        0.151495,
        0.030737,
        -0.292676,
        0.097186,
        0.132762,
        0.148279,
        -0.017104,
        0.016719
      ]
    },
    {
      "weight": [
        [
          -0.437975,
          0.305994,
          -0.163662,
          0.229851,
          0.021515,
          -0.147489,
          0.069551,
          1.427521,
          -0.310396,
          0.020964,
          0.751161,
          0.247502,
          0.200728,
          -0.402804,
          -0.328808,
          0.316807
        ],
        [
          -0.086561,
          0.571539,
          0.229712,
          0.310408,
          -0.05984,
          0.895749,
          0.190745,
          0.112102,
          0.311239,
          0.295995,
          -0.149502,
          -0.01021,
          0.324439,
          0.212071,
          -0.093169,
          -0.148001
        ]
      ],
      "bias": [
        -0.287686,
        0.21895
      ]
    }
  ]
};

// Also attempt to load external coincidence_weights.json if served over HTTP(S)
fetch("coincidence_weights.json")
  .then((res) => (res.ok ? res.json() : null))
  .then((data) => {
    if (data && data.layers) {
      PYTORCH_MODEL = data;
      calculateTransformer();
    }
  })
  .catch(() => {
    // Fallback to embedded weights when opened directly via file://
  });

// ElectriCities Peak kW Demand per Home by Square Footage & Heating Type
const HOME_DEMAND_TABLE = {
  1200: { electric: { summer: 13, winter: 15 }, gas: { summer: 8, winter: 8 } },
  1500: { electric: { summer: 15, winter: 18 }, gas: { summer: 10, winter: 10 } },
  1800: { electric: { summer: 16, winter: 20 }, gas: { summer: 11, winter: 11 } },
  2400: { electric: { summer: 18, winter: 21 }, gas: { summer: 12, winter: 11 } },
  3000: { electric: { summer: 21, winter: 26 }, gas: { summer: 14, winter: 11 } }
};

// ElectriCities Static Coincidence Factor Table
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

function getStaticCoincidenceFactor(customers) {
  if (customers <= 1) return 1.00;
  if (customers >= 20) return 0.37;
  return COINCIDENCE_FACTORS[customers];
}

// Exact PyTorch MLP Forward Pass in JavaScript
function predictPyTorchCoincidence(numHomes, avgSqft, isElectric, numEvs, evKw) {
  const rawFeatures = [numHomes, avgSqft, isElectric, numEvs, numEvs > 0 ? evKw : 0];
  let act = rawFeatures.map((val, idx) => (val - PYTORCH_MODEL.mean[idx]) / PYTORCH_MODEL.std[idx]);

  const layers = PYTORCH_MODEL.layers;
  for (let l = 0; l < layers.length; l++) {
    const { weight, bias } = layers[l];
    const nextAct = new Array(bias.length);
    const isOutputLayer = l === layers.length - 1;

    for (let i = 0; i < bias.length; i++) {
      let sum = bias[i];
      const wRow = weight[i];
      for (let j = 0; j < act.length; j++) {
        sum += wRow[j] * act[j];
      }
      // ReLU on hidden layers, Sigmoid on output layer
      nextAct[i] = isOutputLayer ? 1 / (1 + Math.exp(-sum)) : Math.max(0, sum);
    }
    act = nextAct;
  }

  return {
    cfHome: numHomes === 1 ? 1.0 : act[0],
    cfEv: numEvs <= 1 ? 1.0 : act[1]
  };
}

function calculateTransformer() {
  const method = document.getElementById("coincidenceMethod").value;
  const numHomes = Math.max(1, parseInt(document.getElementById("numHomes").value, 10) || 1);
  const homeSize = document.getElementById("homeSize").value;
  const heatType = document.getElementById("heatType").value;
  const numEvs = Math.max(0, parseInt(document.getElementById("numEvs").value, 10) || 0);
  const evKw = Math.max(0, parseFloat(document.getElementById("evKw").value) || 0);
  const customEvCf = Math.min(100, Math.max(1, parseFloat(document.getElementById("customEvCf").value) || 100)) / 100;

  let pf = parseFloat(document.getElementById("powerFactor").value);
  if (isNaN(pf) || pf <= 0 || pf > 1) pf = 0.95;

  // Toggle custom EV CF input & update method hint
  document.getElementById("customEvCfGroup").style.display = method === "custom" ? "block" : "none";
  const methodHint = document.getElementById("methodHint");
  if (method === "pytorch") {
    methodHint.textContent = "Uses the trained PyTorch MLP (5 -> 32 -> 16 -> 2) to predict separate household and EV coincidence factors.";
  } else if (method === "table") {
    methodHint.textContent = "Applies the ElectriCities customer count table factor equally to both home and EV loads.";
  } else {
    methodHint.textContent = "Applies the ElectriCities table factor to homes and your custom percentage to EVs.";
  }

  // 1. Base home peak demand (kW)
  const unitDemand = HOME_DEMAND_TABLE[homeSize][heatType];
  const connectedHomeSummerKw = numHomes * unitDemand.summer;
  const connectedHomeWinterKw = numHomes * unitDemand.winter;

  // 2. Connected EV demand (kW)
  const connectedEvKw = numEvs * evKw;

  // 3. Determine Coincidence Factors
  let homeCf, evCf;
  if (method === "pytorch") {
    const avgSqft = parseFloat(homeSize);
    const isElectric = heatType === "electric" ? 1.0 : 0.0;
    const pred = predictPyTorchCoincidence(numHomes, avgSqft, isElectric, numEvs, evKw);
    homeCf = pred.cfHome;
    evCf = pred.cfEv;
  } else if (method === "table") {
    homeCf = getStaticCoincidenceFactor(numHomes);
    evCf = homeCf;
  } else {
    homeCf = getStaticCoincidenceFactor(numHomes);
    evCf = customEvCf;
  }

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

  const exceedsMax = !selected;
  if (exceedsMax) {
    selected = TRANSFORMER_RATINGS[TRANSFORMER_RATINGS.length - 1];
  }

  // 6. Governing season
  const summerRatio = summerKva / selected.summerMax;
  const winterRatio = winterKva / selected.winterMax;
  const isWinterGoverning = winterRatio >= summerRatio;

  // Update UI
  document.getElementById("recTransformer").textContent = exceedsMax
    ? "> 167 kVA (Split Load)"
    : `${selected.size} kVA`;

  document.getElementById("governingSeason").textContent = exceedsMax
    ? "Load exceeds single 167 kVA unit limit — divide subdivision into smaller transformer banks"
    : isWinterGoverning
      ? "Governed by Winter Peak Loading (160% Max Rating)"
      : "Governed by Summer Peak Loading (140% Max Rating)";

  document.getElementById("outHomeCf").textContent = `${homeCf.toFixed(2)} (${Math.round(homeCf * 100)}%)`;
  document.getElementById("outEvCf").textContent = numEvs === 0
    ? "N/A (0 EVs)"
    : `${evCf.toFixed(2)} (${Math.round(evCf * 100)}%)`;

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
  const sourceLabel = method === "pytorch" ? "PyTorch Neural Network" : "ElectriCities Lookup";
  document.getElementById("breakdownText").innerHTML = `
    <ul>
      <li><strong>Coincidence Model (${sourceLabel}):</strong> Home CF = <strong>${homeCf.toFixed(3)}</strong>, EV CF = <strong>${numEvs === 0 ? "N/A" : evCf.toFixed(3)}</strong>.</li>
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

document.addEventListener("DOMContentLoaded", () => {
  const inputs = ["coincidenceMethod", "numHomes", "homeSize", "heatType", "numEvs", "evKw", "customEvCf", "powerFactor"];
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
