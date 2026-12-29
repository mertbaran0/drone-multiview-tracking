# Hareketli Çok-Drone Kameralarıyla Yaya Tespiti ve Takibi

Dakic vd. (2025), *A Multi-Drone Multi-View Dataset and Deep Learning Framework for Pedestrian Detection and Tracking* ([arXiv:2511.08615](https://arxiv.org/abs/2511.08615)) makalesinin Python ile yeniden uygulanması ve makaleye iki iyileştirme: 3B gövde hacmi ve iki aşamalı takip.

![Demo](sonuclar/demo_onizleme.gif)

Önerilen sistemin simülasyondaki çıktısından 10 saniye (tamamı: [demo_onerilen.mp4](https://github.com/mertbaran0/drone-multiview-tracking/raw/main/sonuclar/demo_onerilen.mp4), indirip izlenebilir). Solda iki drone'un görüntüsü, sağda kişilerin haritadaki yerleri ve yolları. Yeşil halka kişinin gerçek yeri, turuncu halka ağın zayıf gördüğü ama iki aşamalı takibin kaybetmediği kişidir.

## Problem

Çok kameralı yaya tespiti yöntemleri (MVDet, EarlyBird, TrackTacular) kameraların **sabit ve önceden kalibre** olduğunu varsayar. Kameralar drone'a takılınca kalibrasyon her karede değişir: görüntüler kuş bakışında (BEV) yanlış yere izdüşer ve çok-görüş füzyonu çöker. Makale bu sorunu üç adımla çözer: satranç tahtası ve PnP ile başlangıç kalibrasyonu, SIFT/RANSAC görüntü kaydıyla kalibrasyonun kare kare güncellenmesi ve BEV'de zamansal füzyon.

## Bu depoda neler var?

1. **Makalenin yeniden uygulaması.** MATRIX'i taklit eden bir drone simülatörü (PID ve hız kontrolü, 8 drone, 3 senaryo). Dinamik PnP kalibrasyonu, gerçek görüntüler üzerinde SIFT + oran testi + tohumlanabilir RANSAC ile görüntü kaydı, BEV füzyon CNN'i, Kalman/Macar takibi ve CLEAR-MOT/IDF1 metrikleri. Makaledeki dört deney grubu da tekrarlandı.
2. **İyileştirme 1: 3B hacimsel kuş bakışı füzyonu.** Görüntü öznitelikleri yalnızca zemine değil, dört yükseklik düzlemine (0 / 0,6 / 1,2 / 1,7 m) izdüşürülür. Hareketli dronede gereken tam poz, görüntü kaydının verdiği zemin homografisinden geri kazanılır: `A = K⁻¹H = λ[r1 r2 t]`, `p3 = K(a1×a2)/λ`. Makaledeki ayak noktası z = 0'da korunur (hibrit temsil); böylece ayakları kapanmış kişilerin gövdesi ve başı da doğru konumda üst üste biner.
3. **İyileştirme 2: İki aşamalı takip.** Güçlü tespitler yeni iz başlatabilir. Zayıf tespitler atılmaz, ama yalnızca takibin zaten orada beklediği bir kişiyi sürdürebilir (fikir: ByteTrack). Eşleştirmede düz yürüyüş ve ani dönüş birlikte hesaba katılır (fikir: etkileşimli çoklu model). Takip çevrimiçi çalışır ve görülmeyen kişi için konum uydurmaz.
4. **Denenen ama önerilmeyen yol: ağa verilen hafıza.** Kalman öngörüsü ağa bir önsel kanal olarak verildi (CenterTrack tarzı). Az drone kaldığında ağ kendi hatasını beslediği için çöktü; İyileştirme 2'de hafızanın ağa değil takibe konmasının nedeni budur. Koddaki açıklamalarda bu yol da "İyileştirme 2" adıyla geçer (`kod/hafiza.py`, F konfigürasyonu).
5. **Gerçek veri: WILDTRACK.** YOLOv8n (COCO ve ince ayarlı) ile 7 kameralı gerçek veride BEV füzyonu. Gövde hacmini ve ağa verilen hafızayı gerçek görüntülerde denemek için bir Colab defteri de var: [`wildtrack_colab.ipynb`](wildtrack_colab.ipynb). İyileştirmeler henüz WILDTRACK'te ölçülmedi.

## Hızlı başlangıç

```bash
pip install -r requirements.txt
python kod/demo.py              # önerilen sistem (gövde hacmi + iki aşamalı takip); canlı pencere açar, videoyu kaydeder
python kod/demo.py --yontem A   # makale yöntemi (ayak noktası, Kalman + Macar takibi)
python kod/demo.py --yontem E   # yalnızca gövde hacmi, Kalman + Macar takibi
python kod/demo.py --yontem F   # E + ağa verilen hafıza (denendi, önerilmiyor)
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

Sonuç: solda kutularla işaretlenmiş video, sağda kişilerin kuş bakışı haritası ve izleri. Kişi konumları `izler.csv` olarak da indirilebilir. Kişiler YOLOv8n ile bulunur (ilk çalıştırmada model kendiliğinden iner). Drone kıpırdarsa SIFT tabanlı görüntü kaydı zemini sabit tutar. Birden çok video varsa aynı kişinin farklı videolardaki konumları zeminde birleştirilir. Her şey yerel bilgisayarda çalışır. Simülasyon için eğitilen CNN ve iki aşamalı takip gerçek videolarda kullanılmaz; orada geometrik birleştirme ve Kalman + Macar takibi çalışır. Önerilen sistemin çıktısı arayüzdeki **Simülasyon demosu** sekmesindedir.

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
python kod/deney_takip.py isi           # iki aşamalı takip: ısı haritaları (~280 MB, veri/isi/)
python kod/deney_takip.py ayar          # ayar seçimi, yalnızca doğrulama kareleri
python kod/deney_takip.py test          # test sonuçları -> sonuclar/takip/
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

**Önerilen sistem (karmaşık sahne, 8 drone, 3 eğitim tohumu ortalaması):**

| Yöntem | MODA | MODP | MOTA | IDF1 | Kimlik değişimi |
|---|---|---|---|---|---|
| Makale yöntemi (A) | 95.1 | 78.3 | 92.6 | 76.4 | 91 |
| Makale + iki aşamalı takip | 95.8 | 78.6 | 94.1 | 82.4 | 65 |
| Gövde hacmi (E) | 95.3 | 85.7 | 92.8 | 73.8 | 104 |
| **Gövde hacmi + iki aşamalı takip (önerilen)** | **97.1** | **86.4** | **95.6** | **86.3** | **61** |

"Makale yöntemi" bu depodaki Kalman + Macar sürümüdür; makalenin kendi takip ağıyla karşılaştırma yapılmadı. İki aşamalı takipte tespit ölçütleri takip çıktısından hesaplanır.

**Çalışan drone sayısı azalınca (drone kapatılarak eğitilmiş ağlar, 5 farklı drone seçimi):**

| Çalışan drone | Makale MODA | Önerilen MODA | Makale IDF1 | Önerilen IDF1 |
|---|---|---|---|---|
| 8 | 95.3 | **97.6** | 71.4 | **89.0** |
| 6 | 89.6 | **95.2** | 62.1 | **80.6** |
| 4 | 76.1 | **85.1** | 50.5 | **66.9** |
| 2 | 44.0 | **58.4** | 29.6 | **37.6** |

Önerilen takibin eşikleri drone sayısına göre doğrulama karelerinde seçildi. Bu seçim, sabit eşiklerin iki drone'da makale yöntemini kötüleştirdiği görüldükten sonra eklendi. Aynı seçim makale yöntemine de yapılınca iki drone'daki MODA'sı 49.4 oluyor.

**Eğitimde görülmemiş ikinci sahne (50 kişi, yeniden eğitim ve ayar yok, 3 tohum):**

| Yöntem | MODA | MODP | MOTA | IDF1 | Kimlik değişimi |
|---|---|---|---|---|---|
| Makale yöntemi | 93.7 | 75.5 | 90.4 | 69.4 | 156 |
| Makale + iki aşamalı takip | 94.9 | 76.4 | 92.4 | **76.4** | 123 |
| Gövde hacmi + iki aşamalı takip (önerilen) | **95.9** | **85.9** | **93.5** | 72.1 | **118** |

Zayıf tespitlerin ve dönüş modelinin tek tek etkisi `sonuclar/takip/sekiz_drone.json` dosyasındadır. `e4_karmasik_A_0.pt` modeli bu deney için aynı ayarla yeniden eğitildi.

**Ağ ablasyonu (karmaşık sahne, eski takiple, A/E/F 3 tohum ortalaması):**

Ablasyonda, ayakları kapanan kişiler için kesik kutular üreten daha gerçekçi bir tespit modeli kullanıldığından değerler yukarıdaki tablodan düşüktür.

| Yöntem | MODA | MODP | MOTA | IDF1 | Recall, ayağı ≤1 drone'dan görünen | MODA, 2 kamera kaldığında |
|---|---|---|---|---|---|---|
| A: Makale (ayak noktası, zemin) | 95.1 | 78.3 | 92.6 | 76.4 | 22.2 | 45.9 |
| **E: Ayak + 3B gövde hacmi** | 95.3 | 85.7 | 92.8 | 73.8 | 44.4 | 55.1 |
| F: E + hareket telafili hafıza | 96.2 | 86.2 | 92.5 | 66.7 | 57.1 | 29.9 |

- **3B hacim (E)** tespit doğruluğunu korurken konum hassasiyetini (MODP) ~7 puan artırıyor, kapanmış kişilerde recall'ı iki katına çıkarıyor ve az kamerayla çok daha dayanıklı.
- **Hafıza (F)** tam kamera kapsamında en yüksek MODA'yı veriyor, ama IDF1'i düşürüyor ve yalnızca 2 kamera kaldığında kendini besleyen yanlış pozitif döngüsüne girip çöküyor. Bu yüzden önerilen sistem, E ağının üzerine iki aşamalı takip konarak kuruldu.
- Ayak noktasını tamamen gövdeyle değiştiren ara tasarımlar (B, C, D) ve değiştirilmiş sahne sonuçları `sonuclar/e4/` klasöründe.

Bu sonuçlar simülasyon verisine dayanır; görüş başına kutu tespitleri istatistiksel olarak üretilmiştir.

## Kod yapısı

| Dosya | İçerik |
|---|---|
| `kod/sahne.py`, `kod/render.py` | Drone/yaya simülasyonu, kamera modeli, görüntü sentezi |
| `kod/kalibrasyon.py` | Satranç tahtası + PnP, SIFT eşleme, tohumlanabilir RANSAC, görüntü kaydı |
| `kod/tespit.py`, `kod/tespit_kutu.py` | Görüş başına tespit modelleri (ayak noktası / görünür-parça farkındalıklı kutu) |
| `kod/bev.py`, `kod/hacim.py` | Zemin düzlemi BEV izdüşümü / 3B hacimsel izdüşüm ve homografiden poz kazanımı |
| `kod/model.py` | BEV füzyon CNN'i, odak kaybı, eğitim |
| `kod/iki_asamali.py` | İki aşamalı takip (İyileştirme 2) |
| `kod/hafiza.py`, `kod/takip.py` | Ağa verilen hafıza denemesi, Kalman + Macar takibi |
| `kod/metrikler.py` | MODA, MODP, MOTA, MOTP, IDF1, MT, IDSW |
| `kod/deneyler.py`, `kod/deney_iyilestirme.py` | E0–E3 makale deneyleri, E4–E5 iyileştirme deneyleri |
| `kod/deney_takip.py` | İki aşamalı takibin ayar seçimi ve test deneyleri |
| `kod/wildtrack_hacim.py` | Gövde hacmi ve hafızanın WILDTRACK sürümü (Colab'da çalışır) |
| `kod/demo.py` | Tek komutla çalışan görsel demo |
| `kod/gercek_video.py`, `kod/uygulama.py` | Gerçek drone videoları için işlem hattı (komut satırı da var) ve Gradio web arayüzü |
| `kod/colab_paketi.py` | Drive + Colab için hazır klasörü ve defteri üretir |
| `kod/grafikler*.py` | Şekillerin üretimi |

## Kaynak

K. Dakic, K. Thilakarathna, R. N. Calheiros, T. J. Lim, "A Multi-Drone Multi-View Dataset and Deep Learning Framework for Pedestrian Detection and Tracking," arXiv:2511.08615, 2025. MATRIX veri seti: https://github.com/KostaDakic/MATRIX

İki aşamalı takibin dayandığı çalışmalar:

- Y. Zhang vd., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box," ECCV 2022.
- H. A. P. Blom, Y. Bar-Shalom, "The Interacting Multiple Model Algorithm for Systems with Markovian Switching Coefficients," IEEE Transactions on Automatic Control, 33(8), 780–783, 1988.

## Lisans

Kod MIT lisansıyla paylaşılmaktadır (bkz. [LICENSE](LICENSE)). Yöntem, Dakic vd. (2025, arXiv:2511.08615) makalesine dayanır; makale ve MATRIX veri seti bu repoya dahil değildir.
