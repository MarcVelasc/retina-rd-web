/*
 * Preprocesamiento de la retinografía, portado de Python (funciones_rd.py e ia_rd.py).
 *
 * La red se entrenó con imágenes preparadas por scikit-image, así que aquí se
 * replica el mismo cálculo paso a paso para que la red vea exactamente lo mismo:
 *   canal verde -> CLAHE -> máscara de retina -> 128 x 128 -> valores 0 a 1
 *
 * Todo trabaja con arreglos planos (fila por fila): el píxel (f, c) está en f * ancho + c.
 */
(function (global) {
  'use strict';

  const TAM = 128;                 // lado de la entrada de la red
  const NIVELES_GRIS = 16384;      // skimage trabaja el CLAHE con 14 bits

  // ---------- utilidades ----------

  // np.round redondea los .5 al par más cercano
  function redondearPar(x) {
    const piso = Math.floor(x);
    const resto = x - piso;
    if (resto > 0.5) return piso + 1;
    if (resto < 0.5) return piso;
    return piso % 2 === 0 ? piso : piso + 1;
  }

  // índice "espejo" (numpy 'reflect' / scipy 'mirror'): -1 -> 1, n -> n-2
  function espejo(i, n) {
    if (n === 1) return 0;
    const periodo = 2 * n - 2;
    i = ((i % periodo) + periodo) % periodo;
    return i < n ? i : periodo - i;
  }

  function minMax(arr) {
    let mn = Infinity, mx = -Infinity;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    return [mn, mx];
  }

  // ---------- 1. ¿Parece una retinografía? (ia_rd.parece_retinografia) ----------

  function pareceRetinografia(rgba, alto, ancho) {
    const n = alto * ancho;
    const brillo = new Float64Array(n);
    let zona = 0, sr = 0, sg = 0, sb = 0;
    for (let i = 0; i < n; i++) {
      const r = rgba[4 * i], g = rgba[4 * i + 1], b = rgba[4 * i + 2];
      const br = (r + g + b) / 3;
      brillo[i] = br;
      if (br > 25) { zona++; sr += r; sg += g; sb += b; }
    }
    if (zona / n < 0.15) return false;
    const mr = sr / zona, mg = sg / zona, mb = sb / zona;
    const rojoDomina = mr > 1.2 * mg && mg > mb;

    const a = Math.max(Math.floor(alto / 10), 1);
    const b = Math.max(Math.floor(ancho / 10), 1);
    let suma = 0, cuenta = 0;
    const esquina = (f0, c0) => {
      for (let f = f0; f < f0 + a; f++)
        for (let c = c0; c < c0 + b; c++) { suma += brillo[f * ancho + c]; cuenta++; }
    };
    esquina(0, 0); esquina(0, ancho - b); esquina(alto - a, 0); esquina(alto - a, ancho - b);
    const esquinasOscuras = suma / cuenta < 60;
    return rojoDomina && esquinasOscuras;
  }

  // ---------- 2. Canal verde ----------

  function canalVerde(rgba, alto, ancho) {
    const g = new Uint8Array(alto * ancho);
    for (let i = 0; i < g.length; i++) g[i] = rgba[4 * i + 1];
    return g;
  }

  // ---------- 3. CLAHE (skimage.exposure.equalize_adapthist, clip_limit=0.01) ----------

  // Recorta el histograma y reparte el exceso, igual que skimage.clip_histogram
  function recortarHistograma(hist, limite) {
    const nb = hist.length;
    let exceso = 0;
    for (let i = 0; i < nb; i++) if (hist[i] > limite) { exceso += hist[i] - limite; hist[i] = limite; }

    const incremento = Math.floor(exceso / nb);
    const superior = limite - incremento;
    let bajos = 0;
    for (let i = 0; i < nb; i++) if (hist[i] < superior) { hist[i] += incremento; bajos++; }
    exceso -= bajos * incremento;
    for (let i = 0; i < nb; i++) {
      if (hist[i] >= superior && hist[i] < limite) { exceso += hist[i] - limite; hist[i] = limite; }
    }

    while (exceso > 0) {
      const previo = exceso;
      for (let indice = 0; indice < nb; indice++) {
        let debajo = 0;
        for (let i = 0; i < nb; i++) if (hist[i] < limite) debajo++;
        const paso = Math.max(1, Math.floor(debajo / exceso));
        let sumados = 0;
        for (let i = indice; i < nb; i += paso) {
          if (hist[i] < limite) { hist[i] += 1; sumados++; }
        }
        exceso -= sumados;
        if (exceso <= 0) break;
      }
      if (previo === exceso) break;
    }
    return hist;
  }

  // Devuelve la imagen ecualizada en 0-255 (como ecualizar_CLAHE de funciones_rd.py)
  function clahe(g, alto, ancho, clipLimit = 0.01, nbins = 256) {
    const n = alto * ancho;

    // a) uint8 -> 14 bits, estirando del mínimo al máximo (img_as_uint + rescale_intensity)
    const [gmin, gmax] = minMax(g);
    const imin = gmin * 257, imax = gmax * 257;
    const img = new Uint16Array(n);
    for (let i = 0; i < n; i++) {
      const v = g[i] * 257;
      img[i] = imin !== imax
        ? redondearPar(((v - imin) / (imax - imin)) * (NIVELES_GRIS - 1) + 0)
        : Math.min(v, NIVELES_GRIS - 1);
    }

    // b) tamaño de las regiones: 1/8 de la imagen
    const k0 = Math.max(Math.floor(alto / 8), 1);
    const k1 = Math.max(Math.floor(ancho / 8), 1);

    // c) relleno espejo para que la imagen sea múltiplo de la región
    const p0 = Math.floor(k0 / 2), p1 = Math.floor(k1 / 2);
    const P0 = alto + p0 + ((k0 - (alto % k0)) % k0) + Math.ceil(k0 / 2);
    const P1 = ancho + p1 + ((k1 - (ancho % k1)) % k1) + Math.ceil(k1 / 2);

    // d) cada valor de 14 bits se agrupa en uno de los nbins niveles
    const tamBin = 1 + Math.floor(NIVELES_GRIS / nbins);
    const filasEsp = new Int32Array(P0), colsEsp = new Int32Array(P1);
    for (let f = 0; f < P0; f++) filasEsp[f] = espejo(f - p0, alto);
    for (let c = 0; c < P1; c++) colsEsp[c] = espejo(c - p1, ancho);
    const bin = new Uint16Array(P0 * P1);
    for (let f = 0; f < P0; f++) {
      const base = filasEsp[f] * ancho;
      for (let c = 0; c < P1; c++) bin[f * P1 + c] = Math.floor(img[base + colsEsp[c]] / tamBin);
    }

    // e) histograma recortado y tabla de mapeo de cada región de contexto
    const nh0 = P0 / k0 - 1, nh1 = P1 / k1 - 1;
    const pixReg = k0 * k1;
    const limite = Math.floor(Math.max(clipLimit * pixReg, 1));
    const escala = (NIVELES_GRIS - 1) / pixReg;
    const mapas = new Int32Array(nh0 * nh1 * nbins);
    const hist = new Int32Array(nbins);
    for (let a = 0; a < nh0; a++) {
      for (let b = 0; b < nh1; b++) {
        hist.fill(0);
        const f0 = p0 + a * k0, c0 = p1 + b * k1;
        for (let f = f0; f < f0 + k0; f++) {
          const base = f * P1;
          for (let c = c0; c < c0 + k1; c++) hist[bin[base + c]]++;
        }
        recortarHistograma(hist, limite);
        const off = (a * nh1 + b) * nbins;
        let acum = 0;
        for (let i = 0; i < nbins; i++) {
          acum += hist[i];
          let v = acum * escala + 0;
          if (v > NIVELES_GRIS - 1) v = NIVELES_GRIS - 1;
          mapas[off + i] = Math.trunc(v);
        }
      }
    }

    // f) interpolación bilineal entre las 4 regiones vecinas (acumulado en float32 como skimage)
    const mapa = (a, b) => {
      a = Math.min(Math.max(a - 1, 0), nh0 - 1);
      b = Math.min(Math.max(b - 1, 0), nh1 - 1);
      return (a * nh1 + b) * nbins;
    };
    const fr = Math.fround;
    const res = new Uint16Array(n);
    for (let f = p0; f < p0 + alto; f++) {
      const i = Math.floor(f / k0), cf = (f % k0) / k0, icf = 1 - cf;
      for (let c = p1; c < p1 + ancho; c++) {
        const j = Math.floor(c / k1), cc = (c % k1) / k1, icc = 1 - cc;
        const v = bin[f * P1 + c];
        let acc = 0;
        acc = fr(acc + fr(mapas[mapa(i, j) + v] * (icc * icf)));
        acc = fr(acc + fr(mapas[mapa(i, j + 1) + v] * (cc * icf)));
        acc = fr(acc + fr(mapas[mapa(i + 1, j) + v] * (icc * cf)));
        acc = fr(acc + fr(mapas[mapa(i + 1, j + 1) + v] * (cc * cf)));
        res[(f - p0) * ancho + (c - p1)] = Math.trunc(acc);
      }
    }

    // g) de vuelta a 0-1 y luego a 0-255 (uint8)
    const [rmin, rmax] = minMax(res);
    const out = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const t = rmin !== rmax ? ((res[i] - rmin) / (rmax - rmin)) * 1 + 0 : Math.min(Math.max(res[i], 0), 1);
      out[i] = Math.trunc(t * 255);
    }
    return out;
  }

  // ---------- 4. Morfología binaria (scipy.ndimage, cruz 3x3, borde = 0) ----------

  function dilatar(m, alto, ancho) {
    const o = new Uint8Array(m.length);
    for (let f = 0; f < alto; f++) {
      for (let c = 0; c < ancho; c++) {
        const i = f * ancho + c;
        o[i] = m[i] || (f > 0 && m[i - ancho]) || (f < alto - 1 && m[i + ancho]) ||
          (c > 0 && m[i - 1]) || (c < ancho - 1 && m[i + 1]) ? 1 : 0;
      }
    }
    return o;
  }

  function erosionar(m, alto, ancho) {
    const o = new Uint8Array(m.length);
    for (let f = 0; f < alto; f++) {
      for (let c = 0; c < ancho; c++) {
        const i = f * ancho + c;
        o[i] = m[i] && f > 0 && m[i - ancho] && f < alto - 1 && m[i + ancho] &&
          c > 0 && m[i - 1] && c < ancho - 1 && m[i + 1] ? 1 : 0;
      }
    }
    return o;
  }

  // binary_fill_holes: el fondo que no toca el borde de la imagen pasa a ser parte de la máscara
  function rellenarHuecos(m, alto, ancho) {
    const fuera = new Uint8Array(m.length);
    const cola = new Int32Array(m.length);
    let ini = 0, fin = 0;
    const meter = (i) => { if (!m[i] && !fuera[i]) { fuera[i] = 1; cola[fin++] = i; } };
    for (let c = 0; c < ancho; c++) { meter(c); meter((alto - 1) * ancho + c); }
    for (let f = 0; f < alto; f++) { meter(f * ancho); meter(f * ancho + ancho - 1); }
    while (ini < fin) {
      const i = cola[ini++], f = Math.floor(i / ancho), c = i - f * ancho;
      if (f > 0) meter(i - ancho);
      if (f < alto - 1) meter(i + ancho);
      if (c > 0) meter(i - 1);
      if (c < ancho - 1) meter(i + 1);
    }
    const o = new Uint8Array(m.length);
    for (let i = 0; i < m.length; i++) o[i] = fuera[i] ? 0 : 1;
    return o;
  }

  // funciones_rd.crear_mascara_retina: verde > 10, cierre de 5 iteraciones y relleno de huecos
  function mascaraRetina(g, alto, ancho) {
    let m = new Uint8Array(g.length);
    for (let i = 0; i < g.length; i++) m[i] = g[i] > 10 ? 1 : 0;
    for (let k = 0; k < 5; k++) m = dilatar(m, alto, ancho);
    for (let k = 0; k < 5; k++) m = erosionar(m, alto, ancho);
    return rellenarHuecos(m, alto, ancho);
  }

  // ---------- 5. Redimensionar (skimage.transform.resize, order=1, anti_aliasing) ----------

  function nucleoGauss(sigma) {
    const radio = Math.floor(4 * sigma + 0.5);
    const k = new Float64Array(2 * radio + 1);
    let s = 0;
    for (let x = -radio; x <= radio; x++) { const v = Math.exp(-0.5 / (sigma * sigma) * x * x); k[x + radio] = v; s += v; }
    for (let i = 0; i < k.length; i++) k[i] /= s;
    return k;
  }

  // filtro gaussiano 1D sobre un eje, borde espejo (scipy mode='mirror')
  function gaussEje(src, alto, ancho, sigma, eje) {
    if (sigma <= 1e-15) return src;
    const k = nucleoGauss(sigma), r = (k.length - 1) / 2;
    const o = new Float64Array(src.length);
    if (eje === 0) {
      for (let f = 0; f < alto; f++) {
        for (let c = 0; c < ancho; c++) {
          let s = 0;
          for (let t = -r; t <= r; t++) s += k[t + r] * src[espejo(f + t, alto) * ancho + c];
          o[f * ancho + c] = s;
        }
      }
    } else {
      for (let f = 0; f < alto; f++) {
        const base = f * ancho;
        for (let c = 0; c < ancho; c++) {
          let s = 0;
          for (let t = -r; t <= r; t++) s += k[t + r] * src[base + espejo(c + t, ancho)];
          o[base + c] = s;
        }
      }
    }
    return o;
  }

  // ndimage.zoom(order=1, grid_mode=True, mode='mirror')
  function zoomLineal(src, alto, ancho, nAlto, nAncho) {
    const o = new Float64Array(nAlto * nAncho);
    const ef = alto / nAlto, ec = ancho / nAncho;
    for (let y = 0; y < nAlto; y++) {
      const cy = (y + 0.5) * ef - 0.5;
      const y0 = Math.floor(cy), ty = cy - y0;
      const fa = espejo(y0, alto) * ancho, fb = espejo(y0 + 1, alto) * ancho;
      for (let x = 0; x < nAncho; x++) {
        const cx = (x + 0.5) * ec - 0.5;
        const x0 = Math.floor(cx), tx = cx - x0;
        const ca = espejo(x0, ancho), cb = espejo(x0 + 1, ancho);
        o[y * nAncho + x] =
          (1 - ty) * ((1 - tx) * src[fa + ca] + tx * src[fa + cb]) +
          ty * ((1 - tx) * src[fb + ca] + tx * src[fb + cb]);
      }
    }
    return o;
  }

  function redimensionar(src, alto, ancho, nAlto, nAncho, antiAliasing) {
    const [mn, mx] = minMax(src);
    let f = src;
    if (antiAliasing) {
      f = gaussEje(f, alto, ancho, Math.max(0, (alto / nAlto - 1) / 2), 0);
      f = gaussEje(f, alto, ancho, Math.max(0, (ancho / nAncho - 1) / 2), 1);
    }
    const o = zoomLineal(f, alto, ancho, nAlto, nAncho);
    for (let i = 0; i < o.length; i++) o[i] = Math.min(Math.max(o[i], mn), mx);
    return o;
  }

  // ---------- 6. Entrada de la red (ia_rd.preparar_para_cnn) ----------

  function prepararParaCNN(rgba, alto, ancho) {
    const g = canalVerde(rgba, alto, ancho);
    const gClahe = clahe(g, alto, ancho);
    const mascara = mascaraRetina(g, alto, ancho);
    const enmascarada = new Float64Array(g.length);
    for (let i = 0; i < g.length; i++) enmascarada[i] = mascara[i] ? gClahe[i] : 0;
    const chica = redimensionar(enmascarada, alto, ancho, TAM, TAM, true);
    const x = new Float32Array(TAM * TAM);
    for (let i = 0; i < x.length; i++) x[i] = chica[i] / 255.0;
    return x;
  }

  // Mapa de calor 16x16 -> 128x128, solo dentro de la retina (como en ia_rd.explicar_rd)
  function ajustarMapaCalor(cam16, x128) {
    let cam = redimensionar(Float64Array.from(cam16), 16, 16, TAM, TAM, false);
    let dentro = new Uint8Array(TAM * TAM);
    for (let i = 0; i < dentro.length; i++) dentro[i] = x128[i] > 0.02 ? 1 : 0;
    for (let k = 0; k < 4; k++) dentro = erosionar(dentro, TAM, TAM);
    let mx = 0;
    for (let i = 0; i < cam.length; i++) { cam[i] *= dentro[i]; if (cam[i] > mx) mx = cam[i]; }
    if (mx > 0) for (let i = 0; i < cam.length; i++) cam[i] /= mx;
    return cam;
  }

  // ---------- 7. Recorte automático (fotos sacadas con el celular a una pantalla o papel) ----------
  /*
   * Busca la mancha rojiza más grande (la retina), la recorta y pinta de negro todo lo
   * que la rodea (borde del monitor, barra del navegador, mesa...). Así la foto vuelve a
   * parecerse a una retinografía. Devuelve también qué parte de la foto ocupa la retina.
   */
  function buscarRetina(rgba, alto, ancho) {
    const paso = Math.max(1, Math.ceil(Math.max(alto, ancho) / 240));
    const gA = Math.ceil(alto / paso), gW = Math.ceil(ancho / paso);
    let m = new Uint8Array(gA * gW);
    const brilloCelda = new Float32Array(gA * gW);

    // 1) celdas rojizas (promedio de cada bloque de paso x paso)
    for (let y = 0; y < gA; y++) {
      for (let x = 0; x < gW; x++) {
        let r = 0, g = 0, b = 0, n = 0;
        for (let f = y * paso; f < Math.min((y + 1) * paso, alto); f++) {
          for (let c = x * paso; c < Math.min((x + 1) * paso, ancho); c++) {
            const i = 4 * (f * ancho + c);
            r += rgba[i]; g += rgba[i + 1]; b += rgba[i + 2]; n++;
          }
        }
        r /= n; g /= n; b /= n;
        brilloCelda[y * gW + x] = (r + g + b) / 3;
        m[y * gW + x] = r > 45 && r > 1.15 * g && r - b > 25 ? 1 : 0;
      }
    }

    // 2) se cierran huecos chicos (vasos, disco óptico, lesiones claras)
    for (let k = 0; k < 2; k++) m = dilatar(m, gA, gW);
    for (let k = 0; k < 2; k++) m = erosionar(m, gA, gW);
    m = rellenarHuecos(m, gA, gW);

    // 3) manchas conectadas: se elige la más grande que sea más o menos redonda
    //    (una mesa de madera o una pared también pueden ser rojizas, pero no tienen forma de ojo)
    const etiqueta = new Int32Array(m.length);
    const cola = new Int32Array(m.length);
    let actual = 0, elegida = null, mayor = null;
    for (let s = 0; s < m.length; s++) {
      if (!m[s] || etiqueta[s]) continue;
      actual++;
      let ini = 0, fin = 0, area = 0, f0 = gA, f1 = -1, c0 = gW, c1 = -1;
      cola[fin++] = s; etiqueta[s] = actual;
      while (ini < fin) {
        const i = cola[ini++]; area++;
        const f = Math.floor(i / gW), c = i - f * gW;
        if (f < f0) f0 = f; if (f > f1) f1 = f; if (c < c0) c0 = c; if (c > c1) c1 = c;
        const vecinos = [f > 0 ? i - gW : -1, f < gA - 1 ? i + gW : -1, c > 0 ? i - 1 : -1, c < gW - 1 ? i + 1 : -1];
        for (const v of vecinos) if (v >= 0 && m[v] && !etiqueta[v]) { etiqueta[v] = actual; cola[fin++] = v; }
      }
      const altoCaja = f1 - f0 + 1, anchoCaja = c1 - c0 + 1;
      const toca = [f0 === 0, f1 === gA - 1, c0 === 0, c1 === gW - 1].filter(Boolean).length;
      const cand = {
        id: actual, area, caja: [f0, f1, c0, c1],
        fraccion: area / (gA * gW),
        relleno: area / (altoCaja * anchoCaja),
        proporcion: anchoCaja / altoCaja,
        toca,
      };
      // una retina fotografiada no ocupa dos bordes opuestos de la foto como una mesa o pared
      cand.valida = cand.fraccion > 0.03 && cand.relleno > 0.5 && cand.proporcion > 0.4 &&
        cand.proporcion < 2.5 && toca <= 2;
      if (!mayor || area > mayor.area) mayor = cand;
      if (cand.valida && (!elegida || area > elegida.area)) elegida = cand;
    }
    const comp = elegida || mayor;
    if (!comp) return null;
    const mejor = comp.id, valida = comp.valida, fraccion = comp.fraccion;
    const [f0, f1, c0, c1] = comp.caja;

    // ¿hay cosas claras fuera de la retina? (texto, miniaturas, borde de la pantalla...)
    // En una retinografía de verdad, alrededor de la retina todo es negro.
    // (se mira solo lo que queda lejos del rectángulo de la retina: el borde tenue de la
    //  propia retina no cuenta)
    const lejos = 3;
    let claras = 0;
    for (let i = 0; i < m.length; i++) {
      const f = Math.floor(i / gW), c = i - f * gW;
      const fuera = f < f0 - lejos || f > f1 + lejos || c < c0 - lejos || c > c1 + lejos;
      if (fuera && brilloCelda[i] > 40) claras++;
    }
    const basuraAlrededor = claras / m.length;
    return { valida, fraccion, basuraAlrededor, etiqueta, mejor, paso, gW, caja: [f0, f1, c0, c1] };
  }

  function recortarRetina(rgba, alto, ancho, hallazgo) {
    const { etiqueta, mejor, paso, gW, caja: [f0, f1, c0, c1] } = hallazgo;
    const margen = Math.round(0.04 * Math.max(f1 - f0, c1 - c0));
    const y0 = Math.max(0, (f0 - margen) * paso), y1 = Math.min(alto, (f1 + 1 + margen) * paso);
    const x0 = Math.max(0, (c0 - margen) * paso), x1 = Math.min(ancho, (c1 + 1 + margen) * paso);
    const nA = y1 - y0, nW = x1 - x0;
    const out = new Uint8ClampedArray(nA * nW * 4);
    for (let f = 0; f < nA; f++) {
      for (let c = 0; c < nW; c++) {
        const F = f + y0, C = c + x0;
        const celda = Math.floor(F / paso) * gW + Math.floor(C / paso);
        const o = 4 * (f * nW + c), i = 4 * (F * ancho + C);
        if (etiqueta[celda] === mejor) { out[o] = rgba[i]; out[o + 1] = rgba[i + 1]; out[o + 2] = rgba[i + 2]; }
        out[o + 3] = 255;
      }
    }
    return { rgba: out, alto: nA, ancho: nW };
  }

  global.Preprocesamiento = {
    TAM, pareceRetinografia, canalVerde, clahe, mascaraRetina,
    redimensionar, prepararParaCNN, ajustarMapaCalor, buscarRetina, recortarRetina,
  };
})(typeof window !== 'undefined' ? window : globalThis);
