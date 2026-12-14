# Sentinel-1 SAR ile Gemi Tespiti
### CFAR ve derin öğrenme karşılaştırması, geokodlu çıktı, AIS doğrulaması ve ham SAR odaklama

Bu proje radar sinyal işleme ile uzay jeodezisini birleştiriyor. Sentinel-1 GRD ürününden başlayıp
AIS ile doğrulanmış, coğrafi koordinatlı gemi tespitlerine kadar giden zincirin her halkası
**hazır SAR kütüphanesi kullanılmadan** sıfırdan yazıldı (SNAP, pyroSAR, sarpy ve isce kullanılmıyor).
Yalnızca NumPy/SciPy, C++ ve isteğe bağlı olarak YOLO için Ultralytics kullanılıyor.

**Repo:** https://github.com/EmirhanSaral1903/Sentinel1_SAR_Gemi_Tespiti (gizli; erişim için davet gerekir)

| Modül | İçerik |
|---|---|
| `sarship/io` | SAFE okuyucu: annotation (zamanlama, yörünge, `coordinateConversion`, geolocation grid), kalibrasyon ve gürültü LUT'ları (IPF < 2.9 ve ≥ 2.9), GeoTIFF pencere okuma |
| `sarship/preprocessing` | σ⁰ = (DN² − η)/A² kalibrasyonu, Boxcar, Lee ve Refined Lee filtreleri, kara maskesi (GeoJSON rasterleştirme veya Otsu) |
| `sarship/cfar` | CA-, OS- ve K-dağılımı CFAR'ları; tam Pfa teorisi; **C++ çekirdeği** (`native/cfar.cpp`, OpenMP) |
| `sarship/detection` | Bağlı bileşen kümeleme, boy/en kestirimi, CSV ve GeoJSON çıktısı |
| `sarship/deep` | SSDD (VOC) / HRSID (COCO) → YOLO dönüşümü, eğitim, büyük sahnede karo + NMS ile çıkarım |
| `sarship/evaluation` | IoU eşleştirme, PR/AP, FROC, piksel ROC, NMS |
| `sarship/geocoding` | WGS84, yörünge enterpolasyonu, **titiz menzil-Doppler geokodlama** (ileri ve ters yön), hareketli hedef azimut kayması |
| `sarship/ais` | AIS CSV (MarineCadastre / DMA), görüntü zamanına enterpolasyon, ölü hesap, Macar algoritmasıyla eşleştirme |
| `sarship/focusing` | Ham stripmap eko simülasyonu, **Range-Doppler Algoritması** (Cumming & Wong), IRW/PSLR/ISLR analizi |
| `sarship/simulation` | K-dağılımlı deniz, kara ve gemiler içeren sentetik sahne; S1 benzeri yörünge; format-uyumlu sahte SAFE üreteci |

## Örnek sonuçlar

Aşağıdaki tüm görseller depodaki betiklerle üretildi ve `outputs/` klasöründe duruyor. Gerçek veri
yerine sentetik sahne ve format-uyumlu sahte bir Sentinel-1 ürünü kullanıldı; ayrıntılar ilgili bölümlerde.

| | |
|---|---|
| ![Pfa deneyi](outputs/pfa_experiment.png) | ![CFAR PR ve FROC](outputs/compare_synthetic/pr_froc.png) |
| **Teorik ve gözlenen Pfa.** K clutter'da CA/OS tasarım Pfa'sını 300 kata kadar aşıyor, K-CFAR tutuyor. | **CFAR karşılaştırması.** Sentetik test setinde PR ve FROC eğrileri. |
| ![Uçtan uca demo](outputs/demo/end_to_end.png) | ![RDA nokta hedef](outputs/rda/point_target.png) |
| **Tespit + geokod + AIS.** Azimut kayması düzeltmesiyle AIS konum farkı 71 m'den 15 m'ye iniyor. | **RDA odaklama.** Nokta hedefin menzil ve azimut kesitleri; PSLR −13.28 dB (teori −13.26). |

---

## Kurulum

**Gereksinimler:** Python 3.10 veya üzeri (3.12 ile test edildi), Git. C++ derleyicisi (g++/MinGW-w64
veya clang) isteğe bağlıdır; yoksa her şey NumPy arka ucuyla çalışır, yalnızca OS-CFAR daha yavaştır.

Aşağıdaki komutlar Windows PowerShell içindir. Linux/macOS'ta `.venv\Scripts\python` yerine
`.venv/bin/python` yaz.

**1. Repoyu klonla.** Repo gizli olduğu için önce GitHub'a giriş yapmış olmalısın (`gh auth login` ya da
Git kimlik bilgileri).

```powershell
git clone https://github.com/EmirhanSaral1903/Sentinel1_SAR_Gemi_Tespiti.git
```
```powershell
cd Sentinel1_SAR_Gemi_Tespiti
```

**2. Sanal ortamı oluştur ve bağımlılıkları kur.** `py` başlatıcısı yoksa `python -m venv .venv` kullan.

```powershell
py -3.12 -m venv .venv
```
```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

**3. C++ CFAR çekirdeğini derle (isteğe bağlı).** Derlenmiş kütüphane (`cfar_native.dll` / `.so`)
repoda bulunmaz, her makinede bir kez derlenmesi gerekir. Derleyici bulunamazsa hata verir; bu durumda
adımı atlayabilirsin.

```powershell
.venv\Scripts\python -m sarship.cfar.build_native
```

**4. Kurulumu doğrula.** Tüm testler geçmeli (yaklaşık 30 saniye). C++ kütüphanesi derlenmemişse
arka uç karşılaştırma testi atlanır (skipped), diğerleri yine geçer.

```powershell
.venv\Scripts\python -m pytest -q
```

**5. Veri indirmeden ilk deneme.** Sentetik sahne, yörünge ve AIS ile uçtan uca demo; sonuçlar
`outputs\demo\` klasörüne yazılır.

```powershell
.venv\Scripts\python scripts\demo_end_to_end.py --write-safe
```

**6. YOLO (isteğe bağlı).** Ultralytics, PyTorch'u da kurar; indirme büyüktür (CPU sürümü için birkaç
yüz MB). GPU kullanacaksan PyTorch'u önce pytorch.org'daki CUDA talimatıyla kur.

```powershell
.venv\Scripts\python -m pip install ultralytics
```

Gerçek Sentinel-1 verisiyle çalıştırma için bkz. [Gerçek veriyle çalıştırma](#gerçek-veriyle-çalıştırma).

---

## 1. Ön işleme

**Radyometrik kalibrasyon.** Kalibrasyon ve gürültü vektörleri seyrek (satır, piksel) noktalarında verilir.
Bunlar yalnızca işlenen pencere üzerinde bilineer olarak açılır:
σ⁰ = (DN² − η_menzil·η_azimut) / A_σ². Tam bir GRD sahnesi ~25k×17k pikseldir; bu nedenle tüm
fonksiyonlar pencere (`--window`) ile çalışır.

**Speckle filtreleri** (`preprocessing/speckle.py`). Lee filtresi çarpımsal model I = x·n, Cu² = 1/L üzerine kurulu;
k = var_x/var_I ve x̂ = Ī + k(I − Ī). Refined Lee'de 7×7 pencere içindeki 3×3 alt pencere ortalamalarına
4 yönlü gradyan uygulanır. En güçlü gradyan, 8 kenar hizalı pencereden birini seçer (yarım düzlemler ve
köşegen üçgenler). Testler: homojen alanda ENL en az 5 kat artıyor, ortalama korunuyor, kenarda Refined Lee
hatası boxcar hatasının %60'ından az.

> CFAR filtrelenmemiş yoğunluk üzerinde çalışır: filtre istatistiği (ENL, dağılım) değiştirir ve Pfa
> tasarımını bozar. Filtre yalnızca görselleştirme ve kara maskesi için kullanılır.

**Kara maskesi.** Birincil yöntem: OSM land polygons veya GSHHG kara poligonları (GeoJSON) tie-point
gridinden elde edilen piksel bazında enlem/boylama rasterleştirilir (delikler korunur). Yedek yöntem:
σ⁰ **dB alanında** yumuşatılır, sonra Otsu, morfoloji ve küçük bileşen eleme uygulanır. Otsu, tek
modlu bir histogramı bile ikiye böler. Bu yüzden iki sınıfın ortalamaları arasında 4 dB'den az fark
varsa sahne "kara yok, açık deniz" kabul edilir. Bu kontrol olmadan, karasız bir pencerede denizin
~%30'u kara diye maskeleniyor ve gemiler kayboluyordu. dB'de yumuşatma
kıyı sınırını yansız tutar. Lineer ortalama kullanılsaydı parlak kara birkaç piksel denize taşardı
(sentetik testte IoU yaklaşık 0.80'den 0.90'a çıktı). Ardından metre cinsinden tampon (buffer) uygulanır.

## 2. CFAR'lar ve Pfa teorisi

Pencere: test hücresi, koruma bandı (`guard`) ve kare eğitim halkası (`train`). Kara ve no-data pikselleri
eğitim kümesinden çıkarılır. **Eşik çarpanı, geçerli eğitim hücresi sayısına göre yeniden hesaplanır**;
böylece kıyıda da tasarım Pfa korunur.

| Dedektör | Test | Pfa (L-bakışlı Gamma clutter) |
|---|---|---|
| CA-CFAR | I > α · mean(Z) | Pfa = I_{1/(1+α/N)}(NL, L), L=1 için (1+α/N)^−N |
| OS-CFAR | I > α · Z₍ₖ₎ | Pfa = ∫ Beta(u; k, N−k+1) Q_L(α F⁻¹(u)) du, L=1 için ∏(N−i)/(N−i+α) |
| K-CFAR | I > τ(ν̂) · μ̂ | P(I>T) = ∫ p_Γ(x; ν) Q_L(LT/x) dx (log-dokuda 400 noktalı Gauss-Legendre) |

K-CFAR'da ν, **log-moment** tahmincisiyle bulunur: ln E[I] − E[ln I] = (ln ν − ψ(ν)) + (ln L − ψ(L)).
Bu tahminci, eğitim halkasına taşan gemi piksellerine ikinci moment tahmincisinden çok daha dayanıklı.
τ(ν) tablosu bir kez hesaplanıp log-log uzayda enterpole edilir. İki geçişli sansürleme ile ilk geçiş
tespitleri eğitimden çıkarılır.

Uygulama: CA/OS/K NumPy'de vektörize (integral görüntüler, blok bazlı `np.partition`). CA ve OS ayrıca
C++'ta var (integral görüntü + `std::nth_element`, OpenMP). İki arka uç 1e-7 göreli farkla aynı eşiği
üretiyor. OS-CFAR'da C++ yaklaşık 10 kat hızlı.

### Deney: teorik ve gözlenen Pfa (`scripts/experiment_pfa.py`)

1500×1500 hedefsiz clutter, guard = 4, train = 8 (N = 544):

![pfa](outputs/pfa_experiment.png)

| Clutter | Tasarım Pfa | CA gözlenen | OS gözlenen | K-CFAR gözlenen |
|---|---|---|---|---|
| Gamma L=4.4 | 1e-4 | 1.02e-4 | 0.99e-4 | ~0.9e-4 |
| K ν=4, L=4.4 | 1e-4 | 7.6e-3 (**76x**) | 6.6e-3 (66x) | ~1.0e-4 |
| K ν=1, L=4.4 | 1e-4 | 3.6e-2 (**356x**) | 3.3e-2 (327x) | ~1.1e-4 |

Tam tablo `outputs/pfa_experiment.md` dosyasında. **Yorum:** CA ve OS, Gamma clutter için tam doğru
tasarlanmış. Ancak ν küçüldükçe (pürüzlü deniz, yüksek çözünürlük) deniz yüzeyi K-dağılımına yaklaşır ve
bu iki dedektör tasarım Pfa'sının iki-üç mertebe üstüne çıkar. Bu, operasyonel SAR gemi tespitinin
K-dağılımı CFAR kullanmasının nedenidir. Kalan küçük sapma (~%5–10), μ ve ν'nın sonlu pencereden
tahmin edilmesinden geliyor. "Oracle ν" satırları bu iki etkiyi birbirinden ayırıyor.

## 3. YOLO ile karşılaştırma (SSDD / HRSID)

```powershell
.venv\Scripts\python scripts\prepare_dataset.py ssdd --src data\SSDD --out data\ssdd_yolo
```
```powershell
.venv\Scripts\python scripts\train_yolo.py --data data\ssdd_yolo\dataset.yaml --model yolo11n.pt --epochs 100
```
```powershell
.venv\Scripts\python scripts\compare_cfar_yolo.py --data data\ssdd_yolo --weights outputs\yolo\ship\weights\best.pt
```

* SSDD resmi bölmesi: dosya numarası 1 veya 9 ile bitenler test kümesine gider (klasör adında
  train/test varsa o kullanılır).
* Puanlama: CFAR için gevşek bir tasarım Pfa'sında küme puanı max(I/T) alınır; bu puan üzerinde eşik
  süpürmek, Pfa'yı sıkılaştırmaya denktir. YOLO için kutu güveni kullanılır. Ölçütler: PR + AP (IoU ≥ 0.5,
  VOC all-point) ve **FROC** (Pd – görüntü başına yanlış alarm). FROC, radar ROC'unun nesne tespitindeki
  karşılığıdır. `--criterion center` seçeneği "tespit merkezi GT kutusunda mı" ölçütüne geçer; bu CFAR için
  daha adildir, çünkü CFAR kutuları gövde yerine parlak saçıcıları sarar.
* Veri indirmeden deneme: `prepare_dataset.py synthetic` sentetik bir YOLO veri seti üretir (CFAR için
  float yoğunluk ve kara maskesiyle birlikte).

Sentetik test setindeki sonuçlar (30 görüntü, merkez ölçütü):

| Yöntem | AP |
|---|---|
| CA-CFAR | 0.974 |
| OS-CFAR | 0.947 |
| K-CFAR (log-moment) | **0.993** |

![CFAR PR ve FROC](outputs/compare_synthetic/pr_froc.png)

*Solda PR eğrileri, sağda FROC (görüntü başına yanlış alarm, log eksen). K-CFAR, yanlış alarm
neredeyse sıfırken bile gemilerin ~%95'ini buluyor. OS-CFAR'ın en yüksek puanlı tespitleri arasında
birkaç yanlış alarm var; bu yüzden eğrisi düşük yanlış alarm bölgesinde geride kalıyor.*

YOLO bu grafiğe `--weights` ile eklenir. Depodaki YOLO duman testi (3 epoch, sıfırdan) sadece hattın
çalıştığını doğrulamak içindi; anlamlı bir karşılaştırma için hazır ağırlıktan başlayan tam bir eğitim gerekir.

Gerçek SSDD/HRSID'de beklenen tablo farklıdır: kıyı içi (inshore) görüntülerde, kara maskesi olmadığı için
CFAR liman yapılarında yanlış alarm üretir. YOLO ise bağlamı öğrenir. Açık deniz (offshore) görüntülerde
K-CFAR'ın YOLO'ya yaklaşması beklenir. Bu karşılaştırma projenin ana tartışma konusu.

## 4. Geokodlama ve AIS doğrulaması

**Menzil-Doppler geokodlama** (`geocoding/range_doppler.py`). Piksel (satır, sütun) → azimut zamanı t ve
eğik menzil R (GRD için `srgrCoefficients` polinomu ile). Yer noktası P şu üç denklemin kesişimidir:

```
|P − S(t)| = R                         (menzil küresi)
(P − S(t)) · V(t) = λ R f_dc / 2 = 0   (sıfır-Doppler konisi)
x²/(a+h)² + y²/(a+h)² + z²/(b+h)² = 1   (elipsoid)
```

Çözüm vektörize 3 boyutlu Newton ile yapılır. Ters yönde (enlem/boylam → piksel), Doppler denklemi
üzerinde 1 boyutlu Newton çalışır. Yörünge, en yakın 8 durum vektörüne konum + hız birlikte uydurularak
(Hermite tipi) enterpole edilir.

Doğrulama (testlerde):

* analitik dairesel yörüngeye göre enterpolasyon hatası < 1 mm,
* piksel → coğrafi → piksel gidiş-dönüş hatası < 1e-4 piksel,
* üç denklem mm düzeyinde sağlanıyor,
* GRD piksel aralığı 10.000 m.

Gerçek üründe titiz çözüm, annotation tie-point gridiyle karşılaştırılır ve fark `summary.json`'a yazılır.

**Hareketli gemilerin azimut kayması.** Bakış doğrultusunda v_r hızıyla giden bir hedef, sıfır-Doppler
görüntüsünde Δt = −R v_r / (V_s V_g) kadar kayık görünür (Raney 1971). Sentinel-1 için bu, radyal hızın
her 1 m/s'si başına yaklaşık 100 m demektir; yani "gemi izinden kopmuş görünür" etkisi. AIS ile
doğrulama zinciri şöyle işler:

1. AIS izleri, her geminin **kendi satırının** sıfır-Doppler zamanına enterpole edilir (gerekirse ölü
   hesap, iki iterasyon).
2. SOG/COG → ENU → ECEF hız vektörü hesaplanır, v_r = û·v. Kayma uygulanır.
3. Mesafe kapısıyla (gate) birlikte Macar algoritması (`linear_sum_assignment`) ile bire bir eşleştirme
   yapılır.

Uçtan uca sentetik demo (`scripts/demo_end_to_end.py`): 16 gemi, %20'si "karanlık" (AIS'siz), en büyük
kayma 417 m.

| | Eşleşen | Medyan konum farkı | RMSE |
|---|---|---|---|
| Kayma düzeltmesi yok | 9 / 13 | 71 m | 141 m |
| **Kayma düzeltmesi var** | **11 / 13** | **15 m** | **25 m** |

![demo](outputs/demo/end_to_end.png)

Aynı sahne `--write-safe` ile **format-uyumlu bir mini Sentinel-1 SAFE** olarak yazılıp gerçek veri hattından
geçirildi (DN, kalibrasyon ve gürültü LUT'ları, orbitList, coordinateConversion, geolocationGrid). Okuyucu,
kalibrasyon, titiz geokodlama ve AIS aynı sonucu verdi (kayma düzeltmesiyle medyan fark 15 m).

### Gerçek veriyle çalıştırma

```powershell
.venv\Scripts\python scripts\run_s1_pipeline.py --safe data\S1A_IW_GRDH_1SDV_xxx.SAFE --pol vv --bbox 11.40 56.00 12.10 56.40 --detector k --pfa 1e-6 --land-geojson data\land.geojson --ais data\ais.csv --out outputs\s1_run
```

İşlenecek bölge iki şekilde verilebilir:

* `--bbox LON0 LAT0 LON1 LAT1`: WGS84 derece cinsinden coğrafi kutu. Kutunun kenarları titiz ters
  geokodlama ile piksele çevrilir ve kutuyu kapsayan pencere seçilir. Bir enlem/boylam kutusu radar
  geometrisinde dikdörtgen olmadığı için pencere kutudan biraz büyük çıkar. Kutu görüntüyle hiç
  kesişmiyorsa hata verilir.
* `--window R0 R1 C0 C1`: doğrudan piksel penceresi; önce satırlar (azimut), sonra sütunlar (menzil).

İkisi birlikte kullanılamaz. İkisi de verilmezse tüm sahne işlenir; bu çok bellek ister, önerilmez.

Çıktılar: `detections.csv`, `detections.geojson` (QGIS'te doğrudan açılır), `quicklook.png`, `summary.json`.

Sahte SAFE ürünü üzerinde üretilen örnek `quicklook.png`:

![Sentinel-1 hattı quick-look](outputs/s1_fake_run/quicklook.png)

*Sarı çizgi otomatik kara maskesi, camgöbeği kutular K-CFAR tespitleri (Pfa = 1e-6). Kırmızı ×, AIS
konumlarının yalnızca zaman hizalanmış hâli; yeşil +, hareketli hedef azimut kayması da uygulanmış hâli.
Yeşil işaretler tespitlerin üzerine oturuyor, kırmızılar hızlı gemilerde azimut yönünde yüzlerce metre kayık.*

Veri kaynakları:

* **Sentinel-1 GRD:** Copernicus Data Space Ecosystem (dataspace.copernicus.eu), ücretsiz hesap gerekir.
  IW GRDH ürünü indirilip `.SAFE` klasörü açılır.
* **AIS:** Danimarka Denizcilik Otoritesi (DMA) günlük AIS arşivi (ücretsiz, Danimarka suları; `--ais-preset dma`)
  veya NOAA MarineCadastre (ABD suları). İpucu: Kattegat ya da Øresund üzerinden geçen bir S1 ürünü seçip
  aynı günün DMA dosyasını kullan.
* **Kara poligonları:** osmdata.openstreetmap.de "land polygons" (shapefile; QGIS/ogr2ogr ile ilgili
  bölgeyi GeoJSON'a kırp).
* **SSDD:** Official-SSDD GitHub deposu. **HRSID:** yazarların GitHub sayfası.

## 5. İleri seviye: Range-Doppler Algoritması ile ham SAR odaklama

`sarship/focusing`, `scripts/demo_rda.py`. Nokta hedeflerin demodüle edilmiş ham ekosu simüle edilir:
s₀(τ,η) = w_r · w_a · exp(−j4πf₀R(η)/c) · exp(jπK_r(τ − 2R(η)/c)²), R(η) = √(R₀² + V_r²η²).
Ardından RDA uygulanır:

1. Menzil FFT, replikadan üretilen eşlenik filtre, IFFT (menzil sıkıştırma)
2. Azimut FFT, ardından range-Doppler alanı
3. **RCMC**: ΔR = R₀(1/D − 1), D = √(1 − c²f_η²/(4V_r²f₀²)); 8 musluklu Kaiser-sinc enterpolasyonu,
   menzile bağlı kaydırma
4. Azimut eşlenik filtresi exp(+j4πR₀f₀D/c) (tam hiperbolik faz), azimut IFFT

Parametreler C-bant (f₀ = 5.405 GHz), B = 150 MHz, L_a = 7.5 m. RCM yaklaşık 5.5 menzil hücresi
olacak şekilde seçildi, böylece RCMC'nin etkisi görünür.

| Ölçüt | Teori | Ölçülen |
|---|---|---|
| Menzil IRW | 0.885 m | 0.887 m |
| Menzil PSLR | −13.26 dB | −13.28 dB |
| Azimut IRW | 3.75 m (≈ L_a/2) | 4.12 m (anten deseni ağırlığı nedeniyle genişliyor) |
| Azimut PSLR | (ağırlıklı) | −17.7 dB |
| RCMC olmadan | | azimut IRW 8.55 m, tepe kaybı −7.9 dB |

![Nokta hedef analizi](outputs/rda/point_target.png)

*Merkez hedefin 16 kat örneklenmiş tepki fonksiyonu ve kesitleri. Kırmızı kesikli çizgi teorik sinc
PSLR'ı (−13.26 dB), noktalı çizgi −3 dB seviyesi (IRW ölçümü). Menzilde sinc tepkisi teoriyle örtüşüyor.
Azimutta anten deseni ağırlığı yan lobları düşürüp ana lobu genişletiyor.*

İşlem zincirinin tüm adımları (ham veri, menzil sıkıştırma, RCMC öncesi ve sonrası range-Doppler alanı,
RCMC'siz ve RCMC'li odaklama):

![rda](outputs/rda/rda_chain.png)

---

## Komut özeti

```powershell
.venv\Scripts\python scripts\experiment_pfa.py --size 1500
```
```powershell
.venv\Scripts\python scripts\demo_end_to_end.py --write-safe
```
```powershell
.venv\Scripts\python scripts\demo_rda.py
```
```powershell
.venv\Scripts\python scripts\prepare_dataset.py synthetic --out data\synthetic_yolo --n-train 300 --n-val 60
```
```powershell
.venv\Scripts\python scripts\compare_cfar_yolo.py --data data\synthetic_yolo --criterion center
```

## Kaynaklar

* Cumming, I. & Wong, F. (2005). *Digital Processing of Synthetic Aperture Radar Data*. Artech House.
* Lee, J.-S. (1980, 1981). Speckle filtering / Refined filtering of image noise using local statistics.
* Rohling, H. (1983). Radar CFAR thresholding in clutter and multiple target situations. IEEE TAES.
* Ward, Tough & Watts (2006). *Sea Clutter: Scattering, the K Distribution and Radar Performance*.
* Crisp, D. (2004). The state-of-the-art in ship detection in SAR imagery. DSTO.
* Raney, R. K. (1971). Synthetic aperture imaging radar and moving targets. IEEE TAES.
* ESA: Sentinel-1 Product Specification; Radiometric Calibration of S-1 Level-1 Products;
  Thermal Denoising of Products Generated by the S-1 IPF.
* Zhang, T. et al. (2021). SAR Ship Detection Dataset (SSDD): Official Release and Comprehensive Data Analysis.
* Wei, S. et al. (2020). HRSID: A High-Resolution SAR Images Dataset for Ship Detection and Instance Segmentation.
