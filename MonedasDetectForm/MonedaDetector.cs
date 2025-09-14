using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using OpenCvSharp.Extensions;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace MonedasDetectForm
{
    public class MonedaDetector:IDisposable
    {
        private readonly InferenceSession _session;
        private readonly string[] _labels;
        private readonly int _inputSize;
        private readonly float _confThresh;
        private readonly float _iouThresh;

        private readonly string _inputName;
        private readonly string _outputName;

        public MonedaDetector(string modelPath, string[] labels, int inputSize = 640, float confThreshold = 0.45f, float iouThreshold = 0.45f)
        {
            _labels = labels;
            _inputSize = inputSize;
            _confThresh = confThreshold;
            _iouThresh = iouThreshold;

            var options = new SessionOptions(); // CPU por defecto
            _session = new InferenceSession(modelPath, options);

            // Nombres de I/O (asumimos 1 input, 1 output)
            _inputName = _session.InputMetadata.Keys.First();
            _outputName = _session.OutputMetadata.Keys.First();
        }


        /// <summary>
        /// Realiza la inferencia del modelo YOLO sobre la imagen de entrada.
        /// - Primero preprocesa la imagen para generar un tensor crudo compatible con el modelo (letterbox + normalización + CHW).
        /// - Ejecuta la inferencia usando ONNX Runtime y obtiene la salida del modelo.
        /// - Interpreta el tensor de salida considerando diferentes formatos posibles de YOLOv11/YOLOv8 (con o sin objeto, filas o columnas primero).
        /// - Calcula las coordenadas de las cajas predichas, ajustándolas al tamaño original de la imagen y descartando detecciones con baja confianza.
        /// - Asigna la clase con mayor probabilidad a cada detección.
        /// - Aplica Non-Maximum Suppression (NMS) para eliminar solapamientos innecesarios y devuelve la lista final de detecciones.
        /// </summary>

        public List<Detection> Predict(Mat bgr)
        {
            // Preprocess (letterbox → 640x640 → CHW float32 RGB [0..1])
            var (blob, ratio, padW, padH) = Preprocess(bgr, _inputSize);

            var inputTensor = new DenseTensor<float>(blob, new[] { 1, 3, _inputSize, _inputSize });
            var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(_inputName, inputTensor) };
            var results = _session.Run(inputs);

            try
            {

                // Tomamos la primera salida
                var md = _session.OutputMetadata[_outputName];
                var dims = md.Dimensions.ToArray();

                // Extraemos en float[]
                var outputFloats = results.First(o => o.Name == _outputName).AsEnumerable<float>().ToArray();

                // ---- Soporte YOLOv11 / YOLOv8 ----
                // Esperamos UNO de estos formatos:
                // A) [1, N, 4 + C]       (sin objectness, formato "filas")
                // B) [1, 4 + C, N]       (transpuesto)
                // C) [1, N, 5 + C]       (con objectness, p.ej. exports antiguos)
                // D) [1, 5 + C, N]       (transpuesto con obj)
                // Donde C = _labels.Length
                int C = _labels.Length;
                int batch = dims.Length > 0 ? (dims[0] == 0 ? 1 : dims[0]) : 1;

                // Determinar orientación
                // dims podría tener tamaño 2 o 3. Normalmente 3.
                int dim1 = dims.Length > 1 ? (dims[1] <= 0 ? -1 : dims[1]) : -1;
                int dim2 = dims.Length > 2 ? (dims[2] <= 0 ? -1 : dims[2]) : -1;

                // Funciones helpers para leer según layout
                bool rowsFirst;     // true: [1, N, K]; false: [1, K, N]
                int N, K;

                if (dim1 == (4 + C) || dim1 == (5 + C))
                {
                    // Probable [1, 4+C, N] o [1, 5+C, N]
                    rowsFirst = false;
                    K = dim1;
                    N = dim2;
                }
                else if (dim2 == (4 + C) || dim2 == (5 + C))
                {
                    // Probable [1, N, 4+C] o [1, N, 5+C]
                    rowsFirst = true;
                    N = dim1;
                    K = dim2;
                }
                else
                {
                    // Cuando dims vienen dinámicas (-1), intentamos inferir K por longitud total
                    // total = batch * N * K  (batch suele ser 1)
                    // probamos K=4+C y K=5+C a ver si divide
                    int total = outputFloats.Length;
                    int k1 = 4 + C, k2 = 5 + C;
                    if (total % k1 == 0)
                    {
                        K = k1; N = total / k1; rowsFirst = true;
                    }
                    else if (total % k2 == 0)
                    {
                        K = k2; N = total / k2; rowsFirst = true;
                    }
                    else
                    {
                        throw new InvalidOperationException($"No reconozco el layout de salida. Dims: [{string.Join(",", dims)}], len={total}");
                    }
                }

                bool hasObj = (K == 5 + C);

                float GetVal(int iRow, int jCol) // valor en fila i, col j de un hipotético [N,K]
                {
                    if (rowsFirst)
                    {
                        int idx = iRow * K + jCol;
                        return outputFloats[idx];
                    }
                    else
                    {
                        // [K, N]
                        int idx = jCol * N + iRow;
                        return outputFloats[idx];
                    }
                }

                var raw = new List<Detection>(Math.Min(N, 4096));

                for (int i = 0; i < N; i++)
                {
                    float cx = GetVal(i, 0);
                    float cy = GetVal(i, 1);
                    float bw = GetVal(i, 2);
                    float bh = GetVal(i, 3);

                    bool normalizedBox =
                        cx >= 0 && cx <= 1.2f &&
                        cy >= 0 && cy <= 1.2f &&
                        bw >= 0 && bw <= 1.2f &&
                        bh >= 0 && bh <= 1.2f;

                    // Si vienen normalizadas a [0..1], escálalas a píxeles del lienzo 640x640
                    if (normalizedBox)
                    {
                        cx *= _inputSize;
                        cy *= _inputSize;
                        bw *= _inputSize;
                        bh *= _inputSize;
                    }

                    float obj = hasObj ? GetVal(i, 4) : 1f; // YOLOv11/8 normalmente no usa obj; si no existe → 1

                    // Buscar mejor clase
                    int clsStart = hasObj ? 5 : 4;
                    int best = -1;
                    float bestScore = 0f;

                    for (int c = 0; c < C; c++)
                    {
                        float clsProb = GetVal(i, clsStart + c);
                        float score = hasObj ? (clsProb * obj) : clsProb; // YOLOv11: sin obj
                        if (score > bestScore)
                        {
                            bestScore = score;
                            best = c;
                        }
                    }

                    if (best < 0 || bestScore < _confThresh) continue;

                    // xywh → xyxy (coords sobre el canvas 640x640 letterboxeado)
                    float x1 = cx - bw / 2f;
                    float y1 = cy - bh / 2f;
                    float x2 = cx + bw / 2f;
                    float y2 = cy + bh / 2f;

                    // Revertir letterbox a la imagen original
                    float sx1 = (x1 - padW) / ratio;
                    float sy1 = (y1 - padH) / ratio;
                    float sx2 = (x2 - padW) / ratio;
                    float sy2 = (y2 - padH) / ratio;


                    // Clip
                    sx1 = Math.Clamp(sx1, 0, bgr.Width - 1);
                    sy1 = Math.Clamp(sy1, 0, bgr.Height - 1);
                    sx2 = Math.Clamp(sx2, 0, bgr.Width - 1);
                    sy2 = Math.Clamp(sy2, 0, bgr.Height - 1);

                    raw.Add(new Detection
                    {
                        X1 = sx1,
                        Y1 = sy1,
                        X2 = sx2,
                        Y2 = sy2,
                        Confidence = bestScore,
                        ClassId = best,
                        Label = _labels[best]
                    });
                }

                // NMS por clase
                return Nms(raw, _iouThresh);
            }
            finally
            {
                results.Dispose();
            }
        }


        // <summary>
        /// Diccionario que mapea el nombre de cada moneda detectada a su valor en pesos dominicanos.
        /// Se utiliza para calcular el total de dinero detectado en una imagen.
        /// </summary>

        private readonly Dictionary<string, int> _monedaValores = new Dictionary<string, int>
        {
            { "10 pesos", 10 },
            { "25 pesos", 25 },
            { "5 pesos", 5 }
        };



        /// <summary>
        /// Dibuja las detecciones de monedas sobre la imagen proporcionada y calcula el total en pesos.
        /// Para cada detección en la lista:
        /// - Obtiene el valor de la moneda según su etiqueta.
        /// - Suma ese valor al total de pesos detectados.
        /// - Dibuja un rectángulo verde alrededor de la moneda.
        /// - Muestra la etiqueta de la moneda y su confianza en un cuadro negro encima de la caja.
        /// Finalmente, muestra en la parte inferior de la imagen el total detectado en pesos.
        /// Devuelve un Bitmap con todas las anotaciones y el total calculado.
        /// </summary>

        public (Bitmap, int) DrawDetections(Mat bgr, List<Detection> dets)
        {
            var img = bgr.Clone();
            int totalPesos = 0;

            foreach (var d in dets)
            {

                if (_monedaValores.TryGetValue(d.Label, out int valor))
                    totalPesos += valor;

                Cv2.Rectangle(img, new Rect(
                    (int)d.X1, (int)d.Y1,
                    (int)(d.X2 - d.X1), (int)(d.Y2 - d.Y1)),
                    Scalar.Lime, 2);

                string label = $"{d.Label} {d.Confidence:P0}";
                int baseline;
                var size = Cv2.GetTextSize(label, HersheyFonts.HersheySimplex, 0.7, 2, out baseline);
                var tl = new OpenCvSharp.Point((int)d.X1, (int)d.Y1 - 8);
                var br = new OpenCvSharp.Point((int)d.X1 + size.Width + 10, (int)d.Y1 + 10);
                Cv2.Rectangle(img, tl, br, Scalar.Black, -1);
                Cv2.PutText(img, label, new OpenCvSharp.Point((int)d.X1 + 5, (int)d.Y1 + 5),
                    HersheyFonts.HersheySimplex, 0.7, Scalar.White, 2);
            }

            Cv2.PutText(img, $"Total detectado: {totalPesos} pesos",
            new OpenCvSharp.Point(10, img.Height - 20),
            HersheyFonts.HersheySimplex, 0.9, new Scalar(0, 255, 0), 2, LineTypes.AntiAlias);


            return (OpenCvSharp.Extensions.BitmapConverter.ToBitmap(img), totalPesos);
        }



        /// <summary>
        /// Preprocesa la imagen de entrada para ser usada por el modelo YOLO ONNX.
        /// - Redimensiona la imagen manteniendo la relación de aspecto para que encaje en un lienzo cuadrado de tamaño 'size'.
        /// - Aplica "letterbox" rellenando con color gris (114,114,114) los espacios sobrantes para mantener la proporción.
        /// - Convierte la imagen de BGR a RGB y normaliza los valores de píxeles a [0,1].
        /// - Convierte la imagen en un arreglo unidimensional de floats (tensor crudo) en formato CHW [canales, alto, ancho].
        /// Devuelve:
        /// - blob: tensor crudo de la imagen listo para inferencia,
        /// - ratio: factor de escala usado para redimensionar,
        /// - padW, padH: rellenos horizontales y verticales aplicados durante el letterbox.
        /// </summary>

        private (float[] blob, float ratio, float padW, float padH) Preprocess(Mat bgr, int size)
        {
            int w = bgr.Width, h = bgr.Height;
            float r = Math.Min((float)size / w, (float)size / h);
            int newW = (int)(w * r);
            int newH = (int)(h * r);

            Mat resized = new Mat();
            Cv2.Resize(bgr, resized, new OpenCvSharp.Size(newW, newH));

            Mat letter = new Mat(new OpenCvSharp.Size(size, size), MatType.CV_8UC3, new Scalar(114, 114, 114));
            int dw = (size - newW) / 2;
            int dh = (size - newH) / 2;
            var roi = new Rect(dw, dh, newW, newH);
            resized.CopyTo(new Mat(letter, roi));

            Cv2.CvtColor(letter, letter, ColorConversionCodes.BGR2RGB);
            letter.ConvertTo(letter, MatType.CV_32FC3, 1.0 / 255.0);

            float[] blob = new float[1 * 3 * size * size];
            int idx = 0;
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < size; y++)
                    for (int x = 0; x < size; x++)
                        blob[idx++] = letter.At<Vec3f>(y, x)[c];

            resized.Dispose();
            letter.Dispose();

            return (blob, r, dw, dh);
        }


        /// <summary>
        /// Aplica Non-Maximum Suppression (NMS) a una lista de detecciones para eliminar solapamientos innecesarios.
        /// - Ordena las detecciones por confianza descendente.
        /// - Itera tomando la detección con mayor confianza y elimina todas las que tengan IoU mayor que el umbral (iouThresh) y sean de la misma clase.
        /// - Devuelve una lista de detecciones finales sin solapamientos excesivos.
        /// </summary>

        private static List<Detection> Nms(List<Detection> dets, float iouThresh)
        {
            var result = new List<Detection>();
            var sorted = dets.OrderByDescending(d => d.Confidence).ToList();
            while (sorted.Count > 0)
            {
                var best = sorted[0];
                result.Add(best);
                sorted.RemoveAt(0);

                sorted = sorted.Where(d => IoU(best, d) < iouThresh || d.ClassId != best.ClassId).ToList();
            }
            return result;
        }


        /// <summary>
        /// Calcula el Intersection over Union (IoU) entre dos detecciones.
        /// - IoU = área de intersección / área de unión.
        /// - Se utiliza para medir qué tan solapadas están dos cajas.
        /// - Este valor es usado en NMS para decidir si una detección debe eliminarse por estar demasiado cerca de otra de mayor confianza.
        /// </summary>

        private static float IoU(Detection a, Detection b)
        {
            float x1 = Math.Max(a.X1, b.X1);
            float y1 = Math.Max(a.Y1, b.Y1);
            float x2 = Math.Min(a.X2, b.X2);
            float y2 = Math.Min(a.Y2, b.Y2);

            float inter = Math.Max(0, x2 - x1) * Math.Max(0, y2 - y1);
            float areaA = Math.Max(0, a.X2 - a.X1) * Math.Max(0, a.Y2 - a.Y1);
            float areaB = Math.Max(0, b.X2 - b.X1) * Math.Max(0, b.Y2 - b.Y1);
            float union = areaA + areaB - inter + 1e-6f;
            return inter / union;
        }

        public void Dispose() => _session?.Dispose();

    }
}
