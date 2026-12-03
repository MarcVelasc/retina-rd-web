# Detector de retinopatía diabética (versión web)

Versión web del proyecto de Inteligencia Artificial: una **red neuronal convolucional (CNN)** clasifica una
retinografía (foto del fondo del ojo) como **con o sin retinopatía diabética (RD)**, muestra la probabilidad
y un mapa de calor (Grad-CAM) con las zonas que más pesaron en la decisión.

Se puede usar desde el celular: tomar la foto o subirla, y el análisis se hace **en el mismo dispositivo**,
sin enviar la imagen a ningún servidor.

<img src="docs/captura.jpg" alt="Captura de la aplicación en un celular" width="320">

**Demo:** https://retina-rd-web.vercel.app

## Cómo funciona

La página carga el mismo modelo entrenado en Google Colab (`modelo_rd.keras`) y lo ejecuta con
[TensorFlow.js](https://www.tensorflow.org/js). El preprocesamiento de la imagen se portó a JavaScript
paso a paso desde el código de Python (scikit-image), para que la red vea exactamente lo mismo que al entrenar:

1. **Filtro de retinografía**: si la foto no tiene tonos rojizos y esquinas oscuras, se rechaza.
2. **Canal verde**: donde mejor contrastan los vasos y las lesiones.
3. **CLAHE**: ecualización adaptativa del contraste (misma implementación que `skimage.exposure.equalize_adapthist`).
4. **Máscara de retina**: se apaga el fondo negro.
5. **128 × 128 píxeles, valores 0 a 1**.
6. **CNN**: 4 bloques Conv 3×3 + MaxPooling (32, 64, 128, 128 filtros) → Dense 64 → Dense 1 sigmoid.
7. **Decisión**: corte en 50 %, o 38 % en *modo tamizaje* (elegido con la curva ROC para detectar más enfermos).
8. **Grad-CAM** sobre la última capa convolucional.

**Fotos con la cámara del celular.** Si la foto no parece una retinografía (por ejemplo, una foto a la pantalla
de la computadora, con el borde del monitor o la página blanca alrededor), la app busca la mancha rojiza y redonda
más grande, la recorta y pinta de negro lo que la rodea. Las retinografías normales no se recortan, así que con
ellas el resultado es exactamente el de Python.

Las fotos de más de 1200 píxeles de lado se achican antes de analizarlas, para que sea rápido en el celular
(el resultado cambia menos de 0,05 puntos porcentuales).

## Resultados del modelo

Evaluado con 733 retinografías del dataset APTOS 2019 que la red nunca vio al entrenar:

| Accuracy | Sensibilidad | Especificidad | AUC |
| --- | --- | --- | --- |
| 93,9 % | 92,2 % | 95,6 % | 0,987 |

## Verificación: la web da lo mismo que Python

Se compararon las 30 imágenes de prueba del proyecto, la imagen de Wikimedia Commons y una versión
ampliada de esa imagen (3000 px) entre la app de escritorio (Python) y esta versión web:

- La entrada de la red (128 × 128) es **idéntica píxel por píxel** en todas las imágenes de hasta 1200 px.
- La probabilidad difiere como máximo en **0,02 puntos porcentuales** (por guardar los pesos en float16).
- El mapa de calor Grad-CAM es idéntico.

| Imagen | Diagnóstico real | Python | Web | Diferencia (pp) | Dif. máx. entrada |
| --- | --- | --- | --- | --- | --- |
| grande_eda01.jpg | Con RD | 99.70 % | 99.72 % | 0.020 | 0.1266 |
| rd_mild_16.png | Con RD | 87.66 % | 87.67 % | 0.010 | 0.0000 |
| rd_mild_17.png | Con RD | 85.07 % | 85.07 % | 0.000 | 0.0000 |
| rd_mild_22.png | Con RD | 37.63 % | 37.63 % | 0.000 | 0.0000 |
| rd_mild_23.png | Con RD | 64.49 % | 64.48 % | 0.010 | 0.0000 |
| rd_mild_26.png | Con RD | 76.83 % | 76.83 % | 0.000 | 0.0000 |
| rd_moderate_19.png | Con RD | 99.76 % | 99.76 % | 0.000 | 0.0000 |
| rd_moderate_20.png | Con RD | 99.99 % | 99.99 % | 0.000 | 0.0000 |
| rd_moderate_21.png | Con RD | 99.96 % | 99.96 % | 0.000 | 0.0000 |
| rd_moderate_24.png | Con RD | 99.99 % | 99.99 % | 0.000 | 0.0000 |
| rd_moderate_25.png | Con RD | 99.96 % | 99.96 % | 0.000 | 0.0000 |
| rd_moderate_29.png | Con RD | 98.11 % | 98.11 % | 0.000 | 0.0000 |
| rd_moderate_30.png | Con RD | 99.92 % | 99.92 % | 0.000 | 0.0000 |
| rd_proliferate_dr_18.png | Con RD | 99.33 % | 99.33 % | 0.000 | 0.0000 |
| rd_proliferate_dr_27.png | Con RD | 86.61 % | 86.61 % | 0.000 | 0.0000 |
| rd_proliferate_dr_28.png | Con RD | 100.00 % | 100.00 % | 0.000 | 0.0000 |
| sano_01.png | Sin RD | 4.94 % | 4.94 % | 0.000 | 0.0000 |
| sano_02.png | Sin RD | 69.76 % | 69.76 % | 0.000 | 0.0000 |
| sano_03.png | Sin RD | 4.58 % | 4.58 % | 0.000 | 0.0000 |
| sano_04.png | Sin RD | 5.41 % | 5.41 % | 0.000 | 0.0000 |
| sano_05.png | Sin RD | 2.09 % | 2.09 % | 0.000 | 0.0000 |
| sano_06.png | Sin RD | 5.34 % | 5.34 % | 0.000 | 0.0000 |
| sano_07.png | Sin RD | 0.01 % | 0.01 % | 0.000 | 0.0000 |
| sano_08.png | Sin RD | 3.81 % | 3.81 % | 0.000 | 0.0000 |
| sano_09.png | Sin RD | 1.77 % | 1.77 % | 0.000 | 0.0000 |
| sano_10.png | Sin RD | 13.78 % | 13.79 % | 0.010 | 0.0000 |
| sano_11.png | Sin RD | 0.02 % | 0.02 % | 0.000 | 0.0000 |
| sano_12.png | Sin RD | 0.05 % | 0.05 % | 0.000 | 0.0000 |
| sano_13.png | Sin RD | 4.64 % | 4.64 % | 0.000 | 0.0000 |
| sano_14.png | Sin RD | 0.01 % | 0.01 % | 0.000 | 0.0000 |
| sano_15.png | Sin RD | 4.48 % | 4.48 % | 0.000 | 0.0000 |
| wikimedia_eda01.jpg | Con RD | 99.67 % | 99.67 % | 0.000 | 0.0000 |

## Casos de prueba para la cámara

En `/casos` (https://retina-rd-web.vercel.app/casos) hay 9 retinografías con diagnóstico conocido
(8 del grupo de prueba de APTOS 2019 y 1 de Wikimedia Commons), mostradas en grande sobre fondo negro.
Sirven para la demostración: se abren en la computadora y se les saca foto con el celular desde la app.
Con flechas del teclado se cambia de caso y con la tecla H se ocultan los textos.

Se eligieron casos que la red clasifica bien también al fotografiarlos desde una pantalla. Al probar
con fotos de pantalla se vio que las retinas sanas tienden a subir de probabilidad (reflejos, ruido y
colores distintos a los de un retinógrafo), mientras que las retinas con RD se siguen detectando.

## Limitación encontrada: el encuadre

Al probar el recorte se vio que la red es sensible a **cómo está encuadrada la retina**. En el dataset APTOS,
algunas fotos sanas vienen con mucho margen negro (la retina ocupa menos de la mitad de la imagen); si a esas
mismas fotos se les recorta el margen, la red pasa a marcarlas como enfermas. Es un sesgo del dataset: el
encuadre depende de la clínica y la cámara, y la red aprendió en parte de eso. Con el encuadre más común
(retina que llena casi toda la imagen), el recorte no cambia el diagnóstico. Una mejora futura sería entrenar
con recortes y márgenes variados para que la red no dependa del encuadre.

## Estructura

```
index.html               página
css/estilos.css          estilos (modo claro y oscuro)
js/preprocesamiento.js   canal verde, CLAHE, máscara, redimensión (portado de Python)
js/modelo.js             la CNN y el Grad-CAM
js/app.js                interfaz
js/vendor/               TensorFlow.js (núcleo, CPU y WebGL; ~0,8 MB)
modelo/pesos.bin         pesos de la red en float16 (1,5 MB)
modelo/pesos.json        forma de cada tensor y umbrales
ejemplos/                3 imágenes para probar
casos.html, casos/       página de casos con diagnóstico, para probar con la cámara
vercel.json              caché de archivos estáticos
```

No necesita instalación ni compilación: es una página estática.

## Probar en la computadora

```
python -m http.server 8000
```

y abrir <http://localhost:8000>. (Abrir `index.html` con doble clic no funciona porque el navegador bloquea la
descarga de los pesos desde archivos locales.)

## Publicar en Vercel

1. Entrar a [vercel.com](https://vercel.com) con la cuenta de GitHub.
2. **Add New → Project** y elegir este repositorio.
3. Framework Preset: **Other**. No hace falta comando de build.
4. **Deploy**.

## Créditos

- Modelo y sistema original: proyecto de Inteligencia Artificial, UCB San Pablo, Tarija. Equipo: Favian Paniagua, Julio Cesar y Marco Velasco.
- Dataset de entrenamiento: [APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection) (Aravind Eye Hospital).
- Imagen de ejemplo "De Internet": Wikimedia Commons, *Fundus Proliferative retinopathy EDA01.JPG*.

> Herramienta académica de apoyo al tamizaje. No reemplaza el diagnóstico de un oftalmólogo.
