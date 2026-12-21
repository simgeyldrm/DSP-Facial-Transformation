# DSP Facial Studio

**[Windows için indir](https://github.com/simgeyldrm/DSP-Facial-Transformation/releases/download/v0.1.0/DSP-Facial-Studio-Setup-0.1.0.exe)** · **[Türkçe Kullanım Kılavuzu](https://github.com/simgeyldrm/DSP-Facial-Transformation/releases/download/v0.1.0/DSP-Facial-Studio-0.1.0-TR.pdf)** · **[Akademik Ön Sürüm](https://github.com/simgeyldrm/DSP-Facial-Transformation/releases/tag/v0.1.0)** · **[Lisans](LICENSE)**

[English](README.md) · [Türkçe](README.tr.md) · [Windows kurulumu](docs/INSTALL.md) · [PDF kılavuz](docs/Kullanim-Kilavuzu.pdf) · [Word kılavuz](docs/Kullanim-Kilavuzu.docx)

**Windows x64 · 0.1.0 sürüm adayı · EEE 321 Sayısal İşaret İşleme**

Simge Yıldırım, Ada Babadağ ve Efehan Yılmaz tarafından geliştirilen bu masaüstü uygulamasında bir yüz görüntüsünün rengini, dokusunu ve geometrisini değiştirebilir, ardından farkı frekans alanında inceleyebilirsiniz. Görüntüler bilgisayarınızda işlenir.

**Portrait 01 — Natural** · Özgün → Bal sarısı → Bakır → Altın çerçeve

![Portrait 01 — Natural](docs/images/showcase-01.png)

Üç örnek portre de **yapay zekâ ile yalnızca metinden üretilmiştir**. Düzenlenen her kare uygulamanın ayrı bir işlem sonucudur. [Kaynak ve kullanım koşulları](app/SYNTHETIC-SAMPLES.md)

**Portrait 03 — Curly · Özgün, bakır, gümüş ve siyah çerçeve**

![Portrait 03](docs/images/showcase-03.png)

**Portrait 07 — Dark · Özgün, makyaj, ifade ve altın çerçeve**

![Portrait 07](docs/images/showcase-07.png)

[Görsel kaynakları](docs/FIGURES.md) · İlk seçenek Natural’dır. Filtre deneylerinde Signal Chart seçeneğini kullanın.

## İlk kullanım

1. Windows 11 x64, .NET Framework 4.8 ve [Microsoft Visual C++ x64 çalışma zamanı](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) gerekir. Bu sürüm imzasızdır. Kaynağı ve sürümdeki SHA256SUMS.txt dosyasından SHA-256 değerini doğrulayın. Temiz Windows kurulum testi henüz yapılmadı. Windows bilinmeyen yayıncı uyarısı verebilir. Kaynağı doğrulayamıyorsanız durun.
2. GitHub’da **Releases → v0.1.0 → Assets** bölümünden **DSP-Facial-Studio-Setup-0.1.0.exe** ve **SHA256SUMS.txt** dosyalarını indirin. Kaynak arşivlerinde kurulum programı bulunmaz. Kurulum dosyasını çift tıklayın ve **Browse** ile yazılabilir bir üst klasör seçin. Python kurulumu veya komut satırı gerekmez.
3. Uyumlu NVIDIA donanımında CUDA önerilir. Daha küçük indirme için **Use CPU only** seçeneğini işaretleyin. CPU için yaklaşık 430 MB indirme ve 4 GB boş alan, CUDA için 1,70 GB indirme ve 9 GB boş alan planlayın. Koşulları okuyun. Kabul ediyorsanız **Install** düğmesine basın.
4. Masaüstünde **DSP Facial Studio Online** kısayolunu açın. **Still Studio → Load sample → Portrait 01 — Natural** yolunu izleyin. Bir efekti değiştirip PNG olarak kaydedin. Filtre deneyi için **Signal Chart** örneğini kullanın.

## Mimari ve matematik

İlk MATLAB çalışması, dört çalışma alanı içeren modüler bir Python uygulamasına dönüştü. **Still Studio** özgün görüntüyü korur. **Live Try-On** en güncel kareyi işler ve karşılaştırma panellerini eşler. **Geometry and Segmentation Inspector** yüz işaretlerini ve maskeleri denetler. **DSP Laboratory** uzamsal işlemle frekans alanındaki değişimi ilişkilendirir.

YuNet yüzü bulur. ONNX modelleri yüz işaretleri ile saç ve cilt bölgelerini tahmin eder. Haar ve elle geometri seçimi alternatif sunar. CUDA uyumlu modelleri hızlandırır. OpenGL gözlüğü derinlik bilgisiyle çizer. Görüntü dönüşümlerinde klasik sayısal işaret işleme kullanılır.

I = αF + (1 − α)B modelinde F saçın ön plan rengini, B arka planı, α kaplama oranını gösterir. Ön plan ayrı renklendirilir. Geometrik dönüşümler tek bir ters koordinat eşlemesinde birleşir. Çift doğrusal aradeğerleme, çevredeki dört pikseli uzaklığa göre ağırlıklandırır.

![Gauss filtresi öncesi ve sonrası görüntü ile FFT büyüklükleri](docs/images/fft.png)

Gauss filtresinin çıktısı L ise R = I − L ayrıntıyı verir. Yüksek frekans takviyesi I + kR ile gösterilebilir. Ayrılabilir filtrenin iki boyutlu yanıtı eksen yanıtlarının çarpımıdır. Ölçeklenmemiş ileri FFT için frekans enerjisini piksel sayısına bölerek Parseval eşitliğini sınayabilirsiniz.

## Ölçümler ve sınırlar

Intel i7-12700H, 16 GB RAM ve RTX 3060 Laptop 6 GB kullanılan geçmiş sentetik deneyde her profil için 210 okumanın son 120’si incelendi. Her iki profilde OpenGL, ruj ve gözlük açıktı.

| Profil | Farklı görüntü çifti/sn | Ortanca / P95 gecikme |
|---|---:|---:|
| CPU 480 | 20,20 | 88,88 / 120,68 ms |
| CUDA 480 | 24,21 | 87,04 / 105,89 ms |
| CPU 640 | 12,47 | 130,96 / 148,65 ms |
| CUDA 640 | 15,13 | 118,75 / 138,60 ms |

Gecikme, sentetik okumanın bitişinden Qt çiziminin tamamlanmasına kadar ölçüldü. Kamera ve monitör gecikmeleri kapsam dışıdır. Saç ayrımı, kulak konumu ve hareketli yüzlerde yerleşim hataları görülebilir. Yaş efekti biyolojik yaş tahmini yapmaz.

## Lisans

Özgün proje kodu [PolyForm Noncommercial 1.0.0](LICENSE) koşullarıyla yayımlanmak üzere hazırlanmıştır. İzin verilen amaçlar için kullanım, değişiklik ve yeniden dağıtım mümkündür. Lisansı veya resmî adresini ve [zorunlu bildirimi](AUTHORS.md) koruyun. Kapsam dışı ticari kullanım ayrı izin gerektirir. [Üçüncü taraf lisansları](THIRD_PARTY_NOTICES) kendi koşullarını korur.

[Görsel kaynaklar](docs/FIGURES.md) · [Sürüm notları](RELEASE_NOTES.md) · [Sorun giderme](docs/TROUBLESHOOTING.md) · [Güvenlik](SECURITY.md)

[Lisans incelemesi](docs/LICENSING.md)

[MATLAB örnekleri](legacy/README.md) kaynak ağacındadır. Eski ölçümler dağıtımdan çıkarılmış geliştirme fotoğrafına aittir. Kurulum paketi app/src altındaki kaynakları kullanır.
