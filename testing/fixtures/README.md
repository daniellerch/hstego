# Fixtures de compatibilidad web

| Archivo | Cobertura |
| --- | --- |
| `gray.png`, `rgb.png` | PNG espacial gris y RGB |
| `message-binary.png` | payload binario (PNG) |
| `gray-444.jpg` | JPEG gris 4:4:4 |
| `rgb-420.jpg` | JPEG RGB/YCbCr 4:2:0 |
| `rgb-444.jpg` | JPEG RGB/YCbCr 4:4:4 |
| `rgb-420-progressive.jpg` | JPEG progresivo 4:2:0 |
| `rgb-420-odd.jpg` | JPEG 4:2:0 de 509×507 píxeles |

Los JPEG se generan desde las cubiertas de prueba con ImageMagick y se usan
para probar el puente de coeficientes sin Canvas. El mensaje binario debe
compararse byte a byte tras cada extracción.
