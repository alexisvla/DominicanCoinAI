using OpenCvSharp;
using OpenCvSharp.Extensions;
using System.Windows.Forms;

namespace MonedasDetectForm
{
    public partial class MainForms : Form
    {
        private VideoCapture _cap;
        private Thread _camThread;
        private bool _running = false;

        private MonedaDetector _detector;

        // Cambia esto si quieres ocultar las cajas y mostrar solo texto:
        private bool _soloTexto = false;
        public MainForms()
        {
            InitializeComponent();
            this.Text = "Detección de Monedas RD - YOLO ONNX (CPU)";
            this.FormClosing += MainForm_FormClosing;

            // UI mínima
            var panel = new TableLayoutPanel { Dock = DockStyle.Fill, RowCount = 2 };
            panel.RowStyles.Add(new RowStyle(SizeType.Percent, 90));
            panel.RowStyles.Add(new RowStyle(SizeType.Percent, 10));
            pictureBox = new PictureBox { Dock = DockStyle.Fill, SizeMode = PictureBoxSizeMode.Zoom, BackColor = Color.Black };
            lblInfo = new Label { Dock = DockStyle.Fill, Font = new Font("Segoe UI", 14, FontStyle.Bold), ForeColor = Color.White, BackColor = Color.FromArgb(30, 30, 30), TextAlign = ContentAlignment.MiddleCenter };
            panel.Controls.Add(pictureBox, 0, 0);
            panel.Controls.Add(lblInfo, 0, 1);
            Controls.Add(panel);

            // Ruta del modelo
            string modelPath = System.IO.Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "model", "my_model.onnx");
            _detector = new MonedaDetector(modelPath,
                                         new[] { "10 pesos", "25 pesos", "5 pesos" }, // Asegúrate que coincida con tu entrenamiento
                                         inputSize: 640,
                                         confThreshold: 0.75f,
                                         iouThreshold: 0.45f);

            // Iniciar cámara
            _cap = new VideoCapture(0); // cámara por defecto
            if (!_cap.IsOpened())
            {
                MessageBox.Show("No se pudo abrir la cámara.");
                return;
            }

            _cap.FrameWidth = 640;
            _cap.FrameHeight = 640;

            _running = true;
            _camThread = new Thread(CamLoop) { IsBackground = true };
            _camThread.Start();
        }

        private PictureBox pictureBox;
        private Label lblInfo;


        /// <summary>
        /// Bucle principal de la cámara que captura continuamente frames de video,
        /// ejecuta la inferencia del detector de monedas y actualiza la interfaz gráfica.
        /// Dependiendo de la opción _soloTexto, puede mostrar solo el texto con la moneda 
        /// detectada o dibujar las cajas de detección con etiquetas sobre la imagen.
        /// También actualiza el Label con el total de pesos detectados y la confianza de la detección principal.
        /// </summary>

        private void CamLoop()
        {
            using var frame = new Mat();
            while (_running)
            {
                if (!_cap.Read(frame) || frame.Empty())
                {
                    Thread.Sleep(10);
                    continue;
                }

                // Inference
                var detections = _detector.Predict(frame);

                // Elegimos la moneda de mayor confianza (si existe)
                var top = detections.OrderByDescending(d => d.Confidence).FirstOrDefault();

                // Render
                Bitmap bmp;
                int count = 0;
                if (_soloTexto)
                {
                    // Solo texto en la parte inferior (sin cajas)
                    bmp = frame.ToBitmap();
                    using (var g = Graphics.FromImage(bmp))
                    {
                        string text = top != null
                            ? $"Detectado: {top.Label} ({top.Confidence:P0})"
                            : "Detectado: —";
                        DrawTextBanner(g, bmp.Size, text);
                    }
                }
                else
                {
                    // Con cajas + etiqueta
                    (bmp, count) = _detector.DrawDetections(frame, detections);
                }

                // Actualizar UI
                this.BeginInvoke(new Action(() =>
                {
                    pictureBox.Image?.Dispose();
                    pictureBox.Image = bmp;
                    lblInfo.Text = top != null
                        ? $"Total: {count}  | Confianza: {top.Confidence:P0}"
                        : "Moneda: —";
                }));
            }
        }


        /// <summary>
        /// Dibuja un banner de texto en la parte inferior de la imagen capturada,
        /// con fondo semitransparente y texto centrado. Se utiliza para mostrar 
        /// información como el nombre de la moneda detectada cuando _soloTexto está activado.
        /// </summary>
        /// <param name="g">Objeto Graphics para dibujar sobre la imagen.</param>
        /// <param name="canvas">Tamaño del lienzo donde se dibuja el banner.</param>
        /// <param name="text">Texto a mostrar en el banner.</param>

        private void DrawTextBanner(Graphics g, System.Drawing.Size canvas, string text)
        {
            var padding = 16;
            var rect = new Rectangle(0, canvas.Height - 60, canvas.Width, 60);
            using var bg = new SolidBrush(Color.FromArgb(200, 0, 0, 0));
            g.FillRectangle(bg, rect);
            using var font = new Font("Segoe UI", 22, FontStyle.Bold);
            using var white = new SolidBrush(Color.White);
            var sz = g.MeasureString(text, font);
            var x = (canvas.Width - sz.Width) / 2;
            var y = rect.Top + (rect.Height - sz.Height) / 2;
            g.DrawString(text, font, white, x, y);
        }

        private void MainForm_FormClosing(object sender, FormClosingEventArgs e)
        {
            _running = false;

            // Esperar a que el hilo de la cámara termine
            if (_camThread != null && _camThread.IsAlive)
                _camThread.Join(); // espera hasta que termine

            _cap?.Release();
            _cap?.Dispose();
            _detector?.Dispose();
        }

    }
}
