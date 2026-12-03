/*
 * La CNN entrenada en Colab, ejecutada en el navegador con TensorFlow.js.
 *
 * Arquitectura (igual que en el notebook, sin las capas de aumento de datos,
 * que solo actúan durante el entrenamiento):
 *   128x128x1 -> [Conv 3x3 + ReLU -> MaxPool 2x2] x 4 (32, 64, 128, 128 filtros)
 *             -> Flatten (8192) -> Dense 64 ReLU -> Dense 1 sigmoid
 * Los Dropout tampoco hacen nada al predecir, así que no se incluyen.
 *
 * Las convoluciones corren con TensorFlow.js (GPU del celular si hay WebGL).
 * La parte final (max-pooling, densas y el gradiente para Grad-CAM) se calcula
 * aquí mismo: son pocas operaciones y así no hace falta cargar la librería completa.
 */
(function (global) {
  'use strict';

  let conv = null;     // tensores de las 4 convolucionales
  let densa = null;    // pesos de las densas como arreglos de JS
  let config = null;

  // float16 (como se guardaron los pesos) -> float32
  function mitadAFloat(h) {
    const s = (h & 0x8000) ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const f = h & 0x3ff;
    if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
    if (e === 31) return f ? NaN : s * Infinity;
    return s * Math.pow(2, e - 15) * (1 + f / 1024);
  }

  async function cargar(ruta = 'modelo/') {
    if (conv) return config;
    try {
      if (!(await tf.setBackend('webgl'))) await tf.setBackend('cpu');
    } catch (e) {
      await tf.setBackend('cpu');
    }
    await tf.ready();

    const [cfgResp, binResp] = await Promise.all([fetch(ruta + 'pesos.json'), fetch(ruta + 'pesos.bin')]);
    if (!cfgResp.ok || !binResp.ok) throw new Error('No se pudieron descargar los pesos del modelo');
    config = await cfgResp.json();
    const crudo = new Uint16Array(await binResp.arrayBuffer());
    const tabla = new Float32Array(65536);
    for (let i = 0; i < 65536; i++) tabla[i] = mitadAFloat(i);

    const w = {};
    for (const t of config.tensores) {
      const datos = new Float32Array(t.n);
      for (let i = 0; i < t.n; i++) datos[i] = tabla[crudo[t.inicio + i]];
      w[t.nombre] = { datos, forma: t.forma };
    }
    conv = {};
    for (const n of ['conv1', 'conv2', 'conv3', 'conv4']) {
      conv[n + '_kernel'] = tf.tensor(w[n + '_kernel'].datos, w[n + '_kernel'].forma);
      conv[n + '_bias'] = tf.tensor(w[n + '_bias'].datos, w[n + '_bias'].forma);
    }
    densa = {
      w1: w.densa_kernel.datos, b1: w.densa_bias.datos,     // 8192 x 64
      w2: w.salida_kernel.datos, b2: w.salida_bias.datos[0], // 64 x 1
      entradas: w.densa_kernel.forma[0], ocultas: w.densa_kernel.forma[1],
    };
    return config;
  }

  function convBloque(x, n) {
    return tf.relu(tf.add(tf.conv2d(x, conv[n + '_kernel'], 1, 'same'), conv[n + '_bias']));
  }

  // de la imagen hasta la última convolucional: mapas 16 x 16 x 128
  async function mapasUltimaConv(x128) {
    const t = tf.tidy(() => {
      let h = tf.tensor4d(x128, [1, 128, 128, 1]);
      h = tf.maxPool(convBloque(h, 'conv1'), 2, 2, 'valid');
      h = tf.maxPool(convBloque(h, 'conv2'), 2, 2, 'valid');
      h = tf.maxPool(convBloque(h, 'conv3'), 2, 2, 'valid');
      return convBloque(h, 'conv4');
    });
    const [, alto, ancho, canales] = t.shape;
    const datos = await t.data();
    t.dispose();
    return { datos, alto, ancho, canales };
  }

  /*
   * Predice y explica con Grad-CAM (igual que ia_rd.explicar_rd):
   * el gradiente del logit (valor antes de la sigmoid) respecto a cada mapa de la
   * última convolucional dice qué filtros empujan hacia "RD"; se pinta donde se activaron.
   */
  async function predecirYExplicar(x128) {
    const { datos: M, alto: A, ancho: W, canales: C } = await mapasUltimaConv(x128);
    const pA = A / 2, pW = W / 2;

    // MaxPooling 2x2 (se guarda de qué píxel salió cada máximo, para el gradiente)
    const plano = new Float32Array(pA * pW * C);
    const origen = new Int32Array(pA * pW * C);
    for (let y = 0; y < pA; y++) {
      for (let x = 0; x < pW; x++) {
        for (let c = 0; c < C; c++) {
          let mejor = -Infinity, idx = 0;
          for (let dy = 0; dy < 2; dy++) {
            for (let dx = 0; dx < 2; dx++) {
              const i = ((2 * y + dy) * W + (2 * x + dx)) * C + c;
              if (M[i] > mejor) { mejor = M[i]; idx = i; }
            }
          }
          const k = (y * pW + x) * C + c;
          plano[k] = mejor;
          origen[k] = idx;
        }
      }
    }

    // Dense 64 ReLU -> Dense 1
    const { w1, b1, w2, b2, entradas, ocultas } = densa;
    const pre = new Float64Array(ocultas);
    for (let j = 0; j < ocultas; j++) pre[j] = b1[j];
    for (let i = 0; i < entradas; i++) {
      const v = plano[i];
      if (v === 0) continue;
      const fila = i * ocultas;
      for (let j = 0; j < ocultas; j++) pre[j] += v * w1[fila + j];
    }
    let logit = b2;
    for (let j = 0; j < ocultas; j++) if (pre[j] > 0) logit += pre[j] * w2[j];
    const prob = 1 / (1 + Math.exp(-logit));

    // Gradiente del logit hacia atrás: densa 2 -> ReLU -> densa 1 -> max-pooling
    const gOculta = new Float64Array(ocultas);
    for (let j = 0; j < ocultas; j++) gOculta[j] = pre[j] > 0 ? w2[j] : 0;
    const gMapas = new Float64Array(A * W * C);
    for (let i = 0; i < entradas; i++) {
      const fila = i * ocultas;
      let s = 0;
      for (let j = 0; j < ocultas; j++) s += w1[fila + j] * gOculta[j];
      gMapas[origen[i]] += s;
    }

    // peso de cada filtro = promedio de su gradiente; mapa = ReLU(suma de mapas x peso)
    const pesoFiltro = new Float64Array(C);
    for (let p = 0; p < A * W; p++) for (let c = 0; c < C; c++) pesoFiltro[c] += gMapas[p * C + c];
    for (let c = 0; c < C; c++) pesoFiltro[c] /= A * W;
    const cam16 = new Float64Array(A * W);
    let mx = 0;
    for (let p = 0; p < A * W; p++) {
      let s = 0;
      for (let c = 0; c < C; c++) s += M[p * C + c] * pesoFiltro[c];
      cam16[p] = s > 0 ? s : 0;
      if (cam16[p] > mx) mx = cam16[p];
    }
    if (mx > 0) for (let p = 0; p < cam16.length; p++) cam16[p] /= mx;

    return { prob, logit, cam16 };
  }

  global.ModeloRD = { cargar, predecirYExplicar, umbrales: () => config };
})(window);
