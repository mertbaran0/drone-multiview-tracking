# Hareketli Çok-Drone Kameralarıyla Yaya Tespiti ve Takibi

Dakic vd. (2025), *A Multi-Drone Multi-View Dataset and Deep Learning Framework for Pedestrian Detection and Tracking* ([arXiv:2511.08615](https://arxiv.org/abs/2511.08615)) makalesinin Python ile yeniden uygulanması ve makaleye iki özgün iyileştirme. Yapay zekâ dersi dönem ödevi.

![Demo](sonuclar/demo_onizleme.png)

## Problem

Çok kameralı yaya tespiti yöntemleri (MVDet, EarlyBird, TrackTacular) kameraların **sabit ve önceden kalibre** olduğunu varsayar. Kameralar drone'a takılınca kalibrasyon her karede değişir: görüntüler kuş bakışında (BEV) yanlış yere izdüşer ve çok-görüş füzyonu çöker. Makale bu sorunu üç adımla çözer: satranç tahtası ve PnP ile başlangıç kalibrasyonu, SIFT/RANSAC görüntü kaydıyla kalibrasyonun kare kare güncellenmesi ve BEV'de zamansal füzyon.

## Bu depoda neler var?

1. **Makalenin yeniden uygulaması.** MATRIX'i taklit eden bir drone simülatörü (PID ve hız kontrolü, 8 drone, 3 senaryo). Dinamik PnP kalibrasyonu, gerçek görüntüler üzerinde SIFT + oran testi + tohumlanabilir RANSAC ile görüntü kaydı, BEV füzyon CNN'i, Kalman/Macar takibi ve CLEAR-MOT/IDF1 metrikleri. Makaledeki dört deney grubu da tekrarlandı.
2. **İyileştirme 1: 3B hacimsel kuş bakışı füzyonu.** Görüntü öznitelikleri yalnızca zemine değil, dört yükseklik düzlemine (0 / 0,6 / 1,2 / 1,7 m) izdüşürülür. Hareketli dronede gereken tam poz, görüntü kaydının verdiği zemin homografisinden geri kazanılır: `A = K⁻¹H = λ[r1 r2 t]`, `p3 = K(a1×a2)/λ`. Makaledeki ayak noktası z = 0'da korunur (hibrit temsil); böylece ayakları kapanmış kişilerin gövdesi ve başı da doğru konumda üst üste biner.
3. **İyileştirme 2: Hareket telafili zamansal hafıza.** Takipçinin Kalman durumundan her kişinin bir sonraki karedeki konumu öngörülür ve ağa bir önsel kanal olarak verilir. Amaç, kolon arkasında kalan ya da drone kaybı yüzünden görülmeyen kişileri kaybetmemektir (sınırlılıkları için Sonuçlar'a bakın). Eğitimde CenterTrack tarzı gürültülü önsel, testte tamamen çevrimiçi önsel kullanılır.
4. **Gerçek veri: WILDTRACK.** YOLOv8n (COCO ve ince ayarlı) ile 7 kameralı gerçek veride BEV füzyonu. İyileştirmelerin gerçek görüntülerdeki ablasyonu için bir Colab defteri de var: [`wildtrack_colab.ipynb`](wildtrack_colab.ipynb).

## Hızlı başlangıç

```bash
pip install -r requirements.txt
python kod/demo.py              # önerilen yöntem; canlı pencere açar, videoyu sonuclar/demo_E.mp4 olarak kaydeder
python kod/demo.py --yontem F   # + hareket telafili hafıza
python kod/demo.py --yontem A   # makaledeki temsil (ayak noktası, zemin düzlemi)
python kod/demo.py --sessiz     # pencere açmadan yalnızca videoyu kaydeder
```

Demo için gereken karmaşık sahne verisi ve eğitilmiş modeller depoda bulunur (`veri/`).

### Kendi drone videolarınla (web arayüzü)

```bash
python kod/uygulama.py          # tarayıcıda http://127.0.0.1:7860 açılır
```

Denemek için hazır bir video istersen **Örnek videoyla dene** düğmesi var (video `veri/ornek_videolar/` klasöründe olmalı). Uygulamadaki **Ücretsiz drone videoları** bölümünde indirip deneyebileceğin Pexels videolarının listesi de var.

1. Bir ya da birden çok drone videosu yükle (birden çoksa aynı alanı aynı anda çekmiş olmalı).
2. Her videonun ilk karesinde zemindeki bir dikdörtgenin 4 köşesini A → B → C → D sırasıyla tıkla (yaya geçidi, saha ya da otopark çizgileri gibi).
3. Dikdörtgenin kenar uzunluklarını metre olarak yaz ve **Çalıştır**'a bas.

Sonuç: solda kutularla işaretlenmiş video, sağda kişilerin kuş bakışı haritası ve izleri. Kişi konumları `izler.csv` olarak da indirilebilir. Kişiler YOLOv8n ile bulunur (ilk çalıştırmada model kendiliğinden iner). Drone kıpırdarsa SIFT tabanlı görüntü kaydı zemini sabit tutar. Birden çok video varsa aynı kişinin farklı videolardaki konumları zeminde birleştirilir. Her şey yerel bilgisayarda çalışır. Simülasyon için eğitilen CNN gerçek videolarda kullanılmaz; orada geometrik birleştirme kullanılır.

### Google Colab'da (GPU ile)

```bash
python kod/colab_paketi.py      # drone_takip_colab/ klasörünü (ve .zip'ini) üretir
```

`drone_takip_colab` klasörünü Google Drive'a yükle ve içindeki `Drone_Takip_Colab.ipynb` defterini Colab'da aç. Defter Drive'ı bağlar ve paketleri kurar. Ardından iki yol sunar: web arayüzünü herkese açık geçici bir linkle açmak ya da `kod/gercek_video.py` ile komut satırından çalıştırmak.

Komut satırı örneği:

```bash
python kod/gercek_video.py --video video.mp4 --ilk-kare ilk_kare.png      # köşe koordinatlarını okumak için
python kod/gercek_video.py --video video.mp4 --noktalar "432,125 885,121 1000,310 310,312" --gen 10 --uzun 5
```

## Tüm deneyleri yeniden üretmek

```bash
python kod/veri_hazirla.py 500          # 3 senaryo x 8 drone x 500 kare: simülasyon, render, SIFT eşlemeleri (~1 saat)
python kod/deneyler.py                  # E0-E3: makale deneyleri  -> sonuclar/sonuclar.json
python kod/deney_iyilestirme.py hazirla # kapanma farkındalıklı kutu tespitleri
python kod/deney_iyilestirme.py calistir
python kod/deney_iyilestirme.py ozet    # E4-E5: iyileştirme ablasyonu -> sonuclar/iyilestirme.json
python kod/grafikler.py && python kod/grafikler_iyilestirme.py
python kod/zamanlama.py
```

## Sonuçlar

**Makale deneyleri (karmaşık sahne, 10 RANSAC tohumu):**

| Kalibrasyon | MODA | MOTA | IDF1 |
|---|---|---|---|
| Statik | 27.2 | 20.5 | 20.3 |
| Yalnız PnP | 97.7 | 95.0 | 76.2 |
| PnP + görüntü kaydı (makale) | 97.8 | 96.3 | 88.4 |
| Gerçek kalibrasyon (üst sınır) | 98.2 | 95.5 | 83.8 |

**İyileştirme ablasyonu (karmaşık sahne, A/E/F 3 tohum ortalaması):**

Ablasyonda, ayakları kapanan kişiler için kesik kutular üreten daha gerçekçi bir tespit modeli kullanıldığından değerler yukarıdaki tablodan düşüktür.

| Yöntem | MODA | MODP | MOTA | IDF1 | Recall, ayağı ≤1 drone'dan görünen | MODA, 2 kamera kaldığında |
|---|---|---|---|---|---|---|
| A: Makale (ayak noktası, zemin) | 95.1 | 78.3 | 92.6 | 76.4 | 22.2 | 45.9 |
| **E: Ayak + 3B gövde hacmi (önerilen)** | 95.3 | 85.7 | 92.8 | 73.8 | 44.4 | 55.1 |
| F: E + hareket telafili hafıza | 96.2 | 86.2 | 92.5 | 66.7 | 57.1 | 29.9 |

- **3B hacim (E)** tespit doğruluğunu korurken konum hassasiyetini (MODP) ~7 puan artırıyor, kapanmış kişilerde recall'ı iki katına çıkarıyor ve az kamerayla çok daha dayanıklı.
- **Hafıza (F)** tam kamera kapsamında en yüksek MODA'yı veriyor, ama IDF1'i düşürüyor ve yalnızca 2 kamera kaldığında kendini besleyen yanlış pozitif döngüsüne girip çöküyor. Bu başarısızlık durumu raporda ayrıntılı analiz edildi; bu yüzden önerilen ana yöntem E.
- Ayak noktasını tamamen gövdeyle değiştiren ara tasarımlar (B, C, D) ve değiştirilmiş sahne sonuçları raporun 3.9. bölümünde.

Ayrıntılı Türkçe rapor ve onu üreten betikler, ders değerlendirmesi bittikten sonra repoya eklenecek. Bu sonuçlar simülasyon verisine dayanır; görüş başına kutu tespitleri istatistiksel olarak üretilmiştir.

## Kod yapısı

| Dosya | İçerik |
|---|---|
| `kod/sahne.py`, `kod/render.py` | Drone/yaya simülasyonu, kamera modeli, görüntü sentezi |
| `kod/kalibrasyon.py` | Satranç tahtası + PnP, SIFT eşleme, tohumlanabilir RANSAC, görüntü kaydı |
| `kod/tespit.py`, `kod/tespit_kutu.py` | Görüş başına tespit modelleri (ayak noktası / görünür-parça farkındalıklı kutu) |
| `kod/bev.py`, `kod/hacim.py` | Zemin düzlemi BEV izdüşümü / 3B hacimsel izdüşüm ve homografiden poz kazanımı |
| `kod/model.py` | BEV füzyon CNN'i, odak kaybı, eğitim |
| `kod/hafiza.py`, `kod/takip.py` | Hareket telafili hafıza, Kalman + Macar takibi |
| `kod/metrikler.py` | MODA, MODP, MOTA, MOTP, IDF1, MT, IDSW |
| `kod/deneyler.py`, `kod/deney_iyilestirme.py` | E0–E3 makale deneyleri, E4–E5 iyileştirme deneyleri |
| `kod/wildtrack_hacim.py` | İyileştirmelerin WILDTRACK sürümü (Colab'da çalışır) |
| `kod/demo.py` | Tek komutla çalışan görsel demo |
| `kod/gercek_video.py`, `kod/uygulama.py` | Gerçek drone videoları için işlem hattı (komut satırı da var) ve Gradio web arayüzü |
| `kod/colab_paketi.py` | Drive + Colab için hazır klasörü ve defteri üretir |
| `kod/grafikler*.py` | Şekillerin üretimi |

## Kaynak

K. Dakic, K. Thilakarathna, R. N. Calheiros, T. J. Lim, "A Multi-Drone Multi-View Dataset and Deep Learning Framework for Pedestrian Detection and Tracking," arXiv:2511.08615, 2025. MATRIX veri seti: https://github.com/KostaDakic/MATRIX

## Lisans

Kod MIT lisansıyla paylaşılmaktadır (bkz. [LICENSE](LICENSE)). Yöntem, Dakic vd. (2025, arXiv:2511.08615) makalesine dayanır; makale ve MATRIX veri seti bu repoya dahil değildir.
