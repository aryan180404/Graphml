// Runs the trained model in the browser: a two-layer GraphSAGE network whose score becomes one
// extra column for a Random Forest. It gives the same scores as the Python code (see
// tests/test_browser_model.py). The file model.bin is written by scripts/export_browser_model.py.
(function (root) {
  function load(buffer) {
    const headerLength = new DataView(buffer).getUint32(0, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headerLength)));
    const types = { f4: Float32Array, u4: Uint32Array, u2: Uint16Array, i1: Int8Array };
    const part = {};
    for (const [name, [type, offset, length]] of Object.entries(header.arrays)) {
      part[name] = new types[type](buffer, offset, length);
    }
    return { ...header, part };
  }

  // One layer: weights * own values + weights * average of the payers' values + bias.
  function layer(rows, payers, own, fromPayers, bias) {
    const width = rows[0].length;
    return rows.map((row, i) => {
      const mean = new Float64Array(width);
      for (const p of payers[i]) for (let k = 0; k < width; k++) mean[k] += rows[p][k] / payers[i].length;
      const out = new Float64Array(bias.length);
      for (let o = 0; o < out.length; o++) {
        let sum = bias[o];
        for (let k = 0; k < width; k++) sum += own[o * width + k] * row[k] + fromPayers[o * width + k] * mean[k];
        out[o] = sum;
      }
      return out;
    });
  }

  function networkScores(model, transactions, links) {
    const p = model.part;
    const payers = transactions.map(() => new Set());
    for (const [from, to] of links) payers[to].add(from); // a repeated link counts once
    const lists = payers.map((s) => [...s]);
    const scaled = transactions.map((row) => Float64Array.from(row, (v, k) => (Math.fround(v) - p.mean[k]) / p.std[k]));
    const hidden = layer(scaled, lists, p.own1, p.payers1, p.bias1).map((row) => row.map((v) => Math.max(v, 0)));
    return layer(hidden, lists, p.own2, p.payers2, p.bias2).map(([licit, illicit]) => 1 / (1 + Math.exp(licit - illicit)));
  }

  function forestScore(model, columns) {
    const { feature, value, right, start } = model.part;
    let total = 0;
    for (let t = 0; t < start.length; t++) {
      let node = start[t];
      while (feature[node] >= 0) node = columns[feature[node]] <= value[node] ? node + 1 : start[t] + right[node];
      total += value[node];
    }
    return total / start.length;
  }

  // transactions: rows of raw values in the order of model.feature_names. links: [payer, payee].
  function score(model, transactions, links) {
    const network = networkScores(model, transactions, links);
    return transactions.map((row, i) => ({
      network: network[i],
      final: forestScore(model, Float32Array.from([...row, network[i]])),
    }));
  }

  const api = { load, score };
  if (typeof module !== "undefined") module.exports = api;
  else root.scorer = api;
})(typeof self !== "undefined" ? self : this);
