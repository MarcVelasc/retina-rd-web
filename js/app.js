/*
 * Interfaz: elegir la foto, analizarla y mostrar el resultado.
 * Reglas de decisión y de confianza iguales a las de principal.py.
 */
(function () {
  'use strict';

  const MAX_LADO = 1200;   // fotos más grandes se achican: el resultado casi no cambia y es mucho más rápido
  const $ = (id) => document.getElementById(id);

  let modeloListo = null;   // promesa de carga del modelo
  let ultimo = null;        // último análisis, para recalcular si cambia el modo tamizaje

  // ---------- carga del modelo (en segundo plano, apenas abre la página) ----------

  function cargarModelo() {
    if (!modeloListo) {
      modeloListo = ModeloRD.cargar('modelo/')
        .then((cfg) => {
          $('estado-modelo').textContent = 'Modelo listo · ' + (tf.getBackend() === 'webgl' ? 'usando la GPU' : 'usando el procesador');
          return cfg;
        })
        .catch((e) => {
          $('estado-modelo').textContent = 'No se pudo cargar el modelo. Revisá la conexión y recargá la página.';
          modeloListo = null;
          throw e;
        });
    }
    return modeloListo;
  }

  // ---------- leer la imagen ----------

  function leerImagen(src) {
    return new Promise((resolver, rechazar) => {
      const img = new Image();
      img.onload = () => resolver(img);
      img.onerror = () => rechazar(new Error('No se pudo abrir la imagen'));
      img.src = src;
    });
  }

  function aPixeles(img) {
    let w = img.naturalWidth, h = img.naturalHeight;
    if (Math.max(w, h) > MAX_LADO) {
      const s = MAX_LADO / Math.max(w, h);
      w = Math.round(w * s); h = Math.round(h * s);
    }
    const cv = document.createElement('canvas');
    cv.width = w; cv.height = h;
    const ctx = cv.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, 0, 0, w, h);
    return { rgba: ctx.getImageData(0, 0, w, h).data, alto: h, ancho: w, lienzo: cv };
  }

  // ---------- dibujar ----------

  // colormap "jet" de matplotlib, el mismo que usa la app de escritorio
  function jet(v) {
    const tramo = (pts) => {
      for (let i = 1; i < pts.length; i++) {
        if (v <= pts[i][0]) {
          const [x0, y0] = pts[i - 1], [x1, y1] = pts[i];
          return y0 + (y1 - y0) * (v - x0) / (x1 - x0);
        }
      }
      return pts[pts.length - 1][1];
    };
    return [
      tramo([[0, 0], [0.35, 0], [0.66, 1], [0.89, 1], [1, 0.5]]),
      tramo([[0, 0], [0.125, 0], [0.375, 1], [0.64, 1], [0.91, 0], [1, 0]]),
      tramo([[0, 0.5], [0.11, 1], [0.34, 1], [0.65, 0], [1, 0]]),
    ].map((c) => Math.round(c * 255));
  }

  function matrizALienzo(valores, lado, colorear) {
    const cv = document.createElement('canvas');
    cv.width = lado; cv.height = lado;
    const ctx = cv.getContext('2d');
    const im = ctx.createImageData(lado, lado);
    for (let i = 0; i < valores.length; i++) {
      const [r, g, b, a] = colorear(valores[i]);
      im.data[4 * i] = r; im.data[4 * i + 1] = g; im.data[4 * i + 2] = b; im.data[4 * i + 3] = a;
    }
    ctx.putImageData(im, 0, 0);
    return cv;
  }

  function pintar(destino, ancho, alto, dibujar) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    destino.width = Math.round(ancho * dpr);
    destino.height = Math.round(alto * dpr);
    const ctx = destino.getContext('2d');
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    dibujar(ctx, destino.width, destino.height);
  }

  function dibujarVistas(fuente, x128, calor) {
    const ratio = fuente.alto / fuente.ancho;
    const ancho = 640, alto = Math.round(640 * ratio);

    pintar($('lienzo-original'), ancho, alto, (ctx, w, h) => ctx.drawImage(fuente.lienzo, 0, 0, w, h));

    const gris = matrizALienzo(x128, 128, (v) => { const g = Math.round(v * 255); return [g, g, g, 255]; });
    pintar($('lienzo-red'), 512, 512, (ctx, w, h) => ctx.drawImage(gris, 0, 0, w, h));

    if (calor) {
      // colores "jet" como en la app; la opacidad crece con el valor, así lo que no influyó queda limpio
      const capa = matrizALienzo(calor, 128, (v) => [...jet(v), Math.round(0.62 * Math.pow(v, 0.7) * 255)]);
      pintar($('lienzo-calor'), ancho, alto, (ctx, w, h) => {
        ctx.drawImage(fuente.lienzo, 0, 0, w, h);
        ctx.drawImage(capa, 0, 0, w, h);
      });
    } else {
      pintar($('lienzo-calor'), ancho, alto, (ctx, w, h) => ctx.drawImage(fuente.lienzo, 0, 0, w, h));
    }
  }

  function verVista(vista) {
    document.querySelectorAll('.pestana').forEach((b) => {
      const activa = b.dataset.vista === vista;
      b.classList.toggle('activa', activa);
      b.setAttribute('aria-selected', activa);
    });
    $('lienzo-calor').classList.toggle('oculto', vista !== 'calor');
    $('lienzo-red').classList.toggle('oculto', vista !== 'red');
    $('lienzo-original').classList.toggle('oculto', vista !== 'original');
    $('res-leyenda').classList.toggle('oculto', vista !== 'calor');
  }

  // ---------- mostrar el resultado ----------

  const formato = (p) => (p * 100).toFixed(1).replace('.', ',') + ' %';

  function mostrarResultado() {
    const r = ultimo;
    const tamizaje = $('modo-tamizaje').checked;
    const cfg = ModeloRD.umbrales() || { umbral: 0.5, umbral_tamizaje: 0.3841 };
    const corte = tamizaje ? cfg.umbral_tamizaje : cfg.umbral;

    $('res-archivo').textContent = r.nombre;
    const ver = $('res-veredicto');
    const barra = $('res-barra');
    $('res-corte').style.left = (corte * 100) + '%';
    $('res-corte-texto').textContent = 'corte ' + Math.round(corte * 100) + ' %';

    if (!r.retina) {
      ver.className = 'veredicto aviso';
      ver.innerHTML = icono('aviso') + 'No parece una retinografía';
      $('res-prob').textContent = '0 %';
      barra.style.width = '0%';
      barra.className = 'barra-relleno';
      $('res-confianza').textContent = '';
      $('res-explicacion').textContent =
        'El sistema solo analiza fotos del fondo del ojo a color (retina rojiza sobre fondo negro). ' +
        'Como esta imagen no lo es, no se usa la red y la probabilidad de RD es 0 %.';
      dibujarVistas(r.fuente, new Float32Array(128 * 128), null);
      verVista('original');
      document.querySelector('.pestanas').classList.add('oculto');
      return;
    }

    document.querySelector('.pestanas').classList.remove('oculto');
    const conRD = r.prob >= corte;
    ver.className = 'veredicto ' + (conRD ? 'positivo' : 'negativo');
    ver.innerHTML = icono(conRD ? 'alerta' : 'ok') + (conRD ? 'CON signos de retinopatía' : 'SIN signos de retinopatía');
    $('res-prob').textContent = formato(r.prob);
    barra.style.width = (r.prob * 100) + '%';
    barra.className = 'barra-relleno ' + (conRD ? 'positivo' : 'negativo');

    let confianza;
    if (r.prob >= 0.85 || r.prob <= 0.15) confianza = 'Confianza alta';
    else if (r.prob >= 0.65 || r.prob <= 0.35) confianza = 'Confianza media';
    else confianza = 'Confianza baja: conviene que la revise un especialista';
    $('res-confianza').textContent = confianza;

    $('res-explicacion').textContent = conRD
      ? `La red estima ${formato(r.prob)} de probabilidad de retinopatía, por encima del corte de ${Math.round(corte * 100)} %. ` +
        'En el mapa de calor se ven las zonas que la llevaron a esa decisión. Se recomienda derivar al paciente al oftalmólogo.'
      : `La red estima solo ${formato(r.prob)} de probabilidad de retinopatía, por debajo del corte de ${Math.round(corte * 100)} %. ` +
        'No encontró patrones de lesiones; el mapa de calor queda casi apagado.';

    // como en la app, el mapa se multiplica por la probabilidad: si la red dice "sano", casi no pinta
    const calor = r.calor.map((v) => v * r.prob);
    dibujarVistas(r.fuente, r.x, calor);
  }

  function icono(tipo) {
    const trazos = {
      ok: '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
      alerta: '<circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5M12 16.5v.01"/>',
      aviso: '<path d="M12 3.5l9.5 16.5h-19z"/><path d="M12 10v4.5M12 17.5v.01"/>',
    };
    return `<svg viewBox="0 0 24 24" aria-hidden="true">${trazos[tipo]}</svg>`;
  }

  // ---------- flujo principal ----------

  async function analizar(src, nombre) {
    $('seccion-resultado').classList.remove('oculto');
    $('resultado').classList.add('oculto');
    $('cargando').classList.remove('oculto');
    $('cargando-texto').textContent = 'Preparando la imagen…';
    $('seccion-resultado').scrollIntoView({ behavior: 'smooth', block: 'start' });
    await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 30)));

    try {
      const img = await leerImagen(src);
      let fuente = aPixeles(img);
      let retina = Preprocesamiento.pareceRetinografia(fuente.rgba, fuente.alto, fuente.ancho);

      // Foto sacada con el celular (a una pantalla o un papel): si la retina ocupa poco,
      // hay cosas claras alrededor (texto, bordes) o la foto no pasa el filtro, se recorta la retina y se pinta de negro lo de alrededor.
      // Las retinografías normales (retina grande sobre fondo negro) no se tocan.
      let recortada = false;
      const hallazgo = Preprocesamiento.buscarRetina(fuente.rgba, fuente.alto, fuente.ancho);
      if (hallazgo && hallazgo.valida && (!retina || hallazgo.fraccion < 0.35 || hallazgo.basuraAlrededor > 0.01)) {
        const r = Preprocesamiento.recortarRetina(fuente.rgba, fuente.alto, fuente.ancho, hallazgo);
        if (Preprocesamiento.pareceRetinografia(r.rgba, r.alto, r.ancho)) {
          const cv = document.createElement('canvas');
          cv.width = r.ancho; cv.height = r.alto;
          cv.getContext('2d').putImageData(new ImageData(r.rgba, r.ancho, r.alto), 0, 0);
          fuente = { rgba: r.rgba, alto: r.alto, ancho: r.ancho, lienzo: cv };
          retina = true;
          recortada = true;
        }
      }
      nombre = recortada ? nombre + ' · retina recortada automáticamente' : nombre;

      if (!retina) {
        ultimo = { nombre, fuente, retina: false };
      } else {
        const x = Preprocesamiento.prepararParaCNN(fuente.rgba, fuente.alto, fuente.ancho);
        $('cargando-texto').textContent = 'La red está analizando…';
        await cargarModelo();
        const r = await ModeloRD.predecirYExplicar(x);
        const calor = Preprocesamiento.ajustarMapaCalor(r.cam16, x);
        ultimo = { nombre, fuente, retina: true, prob: r.prob, x, calor: Array.from(calor) };
      }
      mostrarResultado();
      verVista(ultimo.retina ? 'calor' : 'original');
      $('cargando').classList.add('oculto');
      $('resultado').classList.remove('oculto');
    } catch (e) {
      console.error(e);
      $('cargando-texto').textContent = 'No se pudo analizar la imagen. Probá con otra foto.';
      $('cargando').querySelector('.giro').classList.add('oculto');
      setTimeout(() => $('cargando').querySelector('.giro').classList.remove('oculto'), 4000);
    }
  }

  function desdeArchivo(input) {
    const f = input.files && input.files[0];
    if (!f) return;
    const url = URL.createObjectURL(f);
    analizar(url, f.name).finally(() => setTimeout(() => URL.revokeObjectURL(url), 1000));
    input.value = '';
  }

  document.addEventListener('DOMContentLoaded', () => {
    $('entrada-camara').addEventListener('change', (e) => desdeArchivo(e.target));
    $('entrada-galeria').addEventListener('change', (e) => desdeArchivo(e.target));
    document.querySelectorAll('.ejemplo').forEach((b) =>
      b.addEventListener('click', () => analizar(b.dataset.src, b.dataset.nombre)));
    document.querySelectorAll('.pestana').forEach((b) =>
      b.addEventListener('click', () => verVista(b.dataset.vista)));
    $('modo-tamizaje').addEventListener('change', () => { if (ultimo) mostrarResultado(); });
    $('boton-otra').addEventListener('click', () => {
      $('seccion-entrada').scrollIntoView({ behavior: 'smooth', block: 'start' });
    });

    // el modelo se descarga después de mostrar la página, para que abra rápido
    setTimeout(() => cargarModelo().catch(() => {}), 300);
  });
})();
