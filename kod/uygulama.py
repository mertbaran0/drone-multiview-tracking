"""Tarayicida acilan uygulama: kendi drone videolarinda kisi tespiti, kus bakisi harita ve takip.

Calistirma (proje klasorunde):
  py kod/uygulama.py
Tarayicida http://127.0.0.1:7860 adresi acilir.
"""
from __future__ import annotations

import os
import sys
import time

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gercek_video import ROOT, VideoGirdi, font, isle  # noqa: E402

CIKTI = os.path.join(ROOT, "sonuclar", "uygulama")
DEMO_VIDEO = os.path.join(ROOT, "sonuclar", "demo_onerilen.mp4")
ORNEK_KLASOR = os.path.join(ROOT, "veri", "ornek_videolar")
# Hazir ornek: Pexels'ten ucretsiz kavsak videosu; koseler yaya gecidinin beyaz cizgileri (yaklasik 10 x 5 m)
ORNEK = {"yol": os.path.join(ORNEK_KLASOR, "kavsak_720p.mp4"),
         "noktalar": [[432, 125], [885, 121], [1000, 310], [310, 312]], "gen": 10, "uzun": 5}
HARFLER = "ABCD"
SARI = (255, 200, 60)

# Pexels lisansi: ucretsiz, ticari kullanim serbest, kaynak gostermek zorunlu degil.
ORNEK_LINKLER = [
    ("Kalabalık yaya geçidi, tam tepeden", "https://www.pexels.com/video/aerial-view-of-bustling-city-crosswalk-36673526/",
     "En kolay video. Çizgiler belirgin, kişiler net. Köşe olarak yaya geçidinin bir dikdörtgenini seç."),
    ("Kavşak, yaya geçidi ve otobüs", "https://www.pexels.com/video/busy-crosswalk-intersection-scene-from-above-41133259/",
     "Uygulamadaki hazır örnek bu video. Beyaz geçit çizgileri köşe için uygun."),
    ("Kavşakta yayalar, eğik açı", "https://www.pexels.com/video/urban-crosswalk-busy-pedestrian-traffic-41119972/",
     "Aynı çekimcinin aynı kavşaktan başka videoları da var (41119958, 41120130, 41119592)."),
    ("Pembe yaya geçidi, kalabalık cadde", "https://www.pexels.com/video/aerial-view-of-busy-city-intersection-32720576/",
     "Çok kişi ve araç var. Hassas tespit açık olursa daha iyi sonuç verir."),
    ("Kalabalık cadde ve geçit", "https://www.pexels.com/video/busy-urban-street-crosswalk-during-daytime-32840879/",
     "Eğik açı. Geçidin şeritleri köşe için kullanılabilir."),
    ("Shibuya kavşağı (Tokyo)", "https://www.pexels.com/video/aerial-view-of-shibuya-crossing-in-tokyo-37570306/",
     "Çok kalabalık ve kişiler küçük. Zor örnek: hassas tespiti aç, süreyi kısa tut."),
    ("Yaya geçidi, tepeden", "https://www.pexels.com/video/aerial-view-of-urban-pedestrian-crossing-30935166/",
     "4K ve kısa (yaklaşık 17 s). Kişiler küçük göründüğü için hassas tespiti aç."),
]

CSS = """
.gradio-container {max-width: 1320px !important; margin: auto;}
#hero {background: radial-gradient(1200px 300px at 10% -20%, rgba(51,140,237,.35), transparent),
        linear-gradient(135deg, #111827 0%, #0b1220 100%);
       border: 1px solid #1f2937; border-radius: 20px; padding: 28px 32px; margin-bottom: 8px;}
#hero h1 {font-size: 30px; font-weight: 700; margin: 0 0 6px 0; color: #f3f4f6; letter-spacing: -.02em;}
#hero p {color: #9ca3af; margin: 0 0 14px 0; font-size: 15px;}
.pill {display: inline-block; padding: 4px 12px; margin: 0 6px 6px 0; border-radius: 999px; font-size: 12.5px;
       background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.10); color: #d1d5db;}
.kart {border: 1px solid var(--border-color-primary) !important; border-radius: 16px !important;
       padding: 16px !important; background: var(--background-fill-secondary) !important; gap: 10px !important;}
.kart .block, .kart .form {background: transparent !important;}
.adim {display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 15px; margin: 2px 0 4px 2px;}
.adim .no {width: 26px; height: 26px; border-radius: 50%; display: inline-flex; align-items: center;
           justify-content: center; background: #338ced; color: #fff; font-size: 13px; font-weight: 700;}
.adim .alt {font-weight: 400; color: var(--body-text-color-subdued); font-size: 13px;}
#calis {height: 54px; font-size: 17px !important; font-weight: 700 !important; border-radius: 14px !important;
        background: linear-gradient(90deg, #2563eb, #338ced) !important; border: none !important;}
#ornek-btn {border-radius: 12px !important;}
.statlar {display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px;}
.stat {border: 1px solid var(--border-color-primary); border-radius: 16px; padding: 16px 18px;
       background: var(--background-fill-secondary);}
.stat .etiket {font-size: 12px; letter-spacing: .06em; text-transform: uppercase;
               color: var(--body-text-color-subdued);}
.stat .deger {font-size: 34px; font-weight: 700; line-height: 1.15; margin-top: 4px;}
.stat .not {font-size: 12.5px; color: var(--body-text-color-subdued);}
.linkler a {color: #60a5fa; text-decoration: none; font-weight: 600;}
.linkler li {margin-bottom: 8px;}
.linkler .aciklama {color: var(--body-text-color-subdued); font-size: 13px;}
.adimlar {display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px;}
.adimlar .kutu {border: 1px solid var(--border-color-primary); border-radius: 16px; padding: 16px;
                background: var(--background-fill-secondary);}
.adimlar .kutu b {display: block; margin-bottom: 6px; font-size: 15px;}
.adimlar .kutu span {color: var(--body-text-color-subdued); font-size: 13.5px; line-height: 1.5;}
#tahmin {color: var(--body-text-color-subdued); font-size: 13px; text-align: center;}
footer {display: none !important;}
"""

KOYU_TEMA_JS = """() => { document.body.classList.add('dark'); }"""


def adim(no, baslik, alt=""):
    return gr.HTML(f"<div class='adim'><span class='no'>{no}</span>{baslik}"
                   f"{f'<span class=alt>· {alt}</span>' if alt else ''}</div>")


def _ilk_kare(yol):
    cap = cv2.VideoCapture(yol)
    ok, kare = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not ok:
        raise gr.Error(f"Video okunamadı: {os.path.basename(yol)}")
    return kare[:, :, ::-1].copy(), (n / fps if n > 0 else 0.0)


def _ciz(kare, noktalar):
    """Ilk kareye tiklanan koseleri ve aradaki cizgileri cizer."""
    pil = Image.fromarray(kare).convert("RGBA")
    ust = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ust)
    r = max(7, kare.shape[1] // 150)
    f = font(max(18, kare.shape[1] // 48))
    if len(noktalar) == 4:
        d.polygon([tuple(p) for p in noktalar], fill=SARI + (45,))
    if len(noktalar) > 1:
        d.line([tuple(p) for p in noktalar] + ([tuple(noktalar[0])] if len(noktalar) == 4 else []),
               fill=SARI + (255,), width=max(3, r // 2), joint="curve")
    for p, h in zip(noktalar, HARFLER):
        d.ellipse([p[0] - r - 3, p[1] - r - 3, p[0] + r + 3, p[1] + r + 3], fill=(20, 20, 20, 230))
        d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=SARI + (255,))
        d.text((p[0] + r + 6, p[1]), h, fill=(255, 255, 255, 255), font=f, anchor="lm",
               stroke_width=4, stroke_fill=(20, 20, 20, 255))
    return np.array(Image.alpha_composite(pil, ust).convert("RGB"))


def _secenekler(durum):
    return [f"Video {i + 1}: {v['ad']}" for i, v in enumerate(durum)]


def _durum_metni(durum):
    if not durum:
        return "Henüz video yok. Video yükle ya da örnek videoyla dene."
    satir = []
    for i, v in enumerate(durum):
        n = len(v["noktalar"])
        isaret = "✅ hazır" if n == 4 else f"🟡 {n}/4 köşe · sıradaki: **{HARFLER[n]}**"
        satir.append(f"**Video {i + 1}** · {v['ad']} · {v['sure']:.0f} s · {isaret}")
    return "  \n".join(satir)


def _video_ekle(yollar, noktalar=None):
    durum = []
    for yol in yollar:
        kare, sure = _ilk_kare(yol)
        durum.append({"yol": yol, "ad": os.path.basename(yol), "kare": kare,
                      "noktalar": [list(p) for p in (noktalar or [])], "sure": sure})
    secim = _secenekler(durum)
    return (durum, gr.update(choices=secim, value=secim[0] if secim else None),
            _ciz(durum[0]["kare"], durum[0]["noktalar"]) if durum else None, _durum_metni(durum))


def yukle(dosyalar):
    yollar = [d if isinstance(d, str) else d.name for d in (dosyalar or [])]
    return _video_ekle(yollar)


def ornek_yukle():
    durum, secim, resim, bilgi = _video_ekle([ORNEK["yol"]], ORNEK["noktalar"])
    return [ORNEK["yol"]], durum, secim, resim, bilgi, ORNEK["gen"], ORNEK["uzun"]


def _indis(secim):
    return int(secim.split(":")[0].split()[1]) - 1 if secim else 0


def goster(durum, secim):
    if not durum:
        return None
    v = durum[_indis(secim)]
    return _ciz(v["kare"], v["noktalar"])


def tikla(durum, secim, evt: gr.SelectData):
    if not durum:
        return None, _durum_metni(durum)
    v = durum[_indis(secim)]
    if len(v["noktalar"]) < 4:
        v["noktalar"].append([float(evt.index[0]), float(evt.index[1])])
    return _ciz(v["kare"], v["noktalar"]), _durum_metni(durum)


def geri_al(durum, secim):
    if not durum:
        return None, _durum_metni(durum)
    v = durum[_indis(secim)]
    if v["noktalar"]:
        v["noktalar"].pop()
    return _ciz(v["kare"], v["noktalar"]), _durum_metni(durum)


def sifirla(durum, secim):
    if not durum:
        return None, _durum_metni(durum)
    v = durum[_indis(secim)]
    v["noktalar"] = []
    return _ciz(v["kare"], v["noktalar"]), _durum_metni(durum)


def tahmin(durum, islem_fps, sure):
    n = max(1, len(durum or []))
    sure_v = min([sure] + [v["sure"] for v in (durum or []) if v["sure"] > 0])
    kare = int(sure_v * islem_fps)
    alt, ust = kare * n * 0.8 / 60, kare * n * 2.0 / 60
    return f"{kare} kare işlenecek · bu bilgisayarda yaklaşık {max(alt, 0.1):.0f}–{max(ust, 0.5):.0f} dakika sürer"


def _stat(etiket, deger, not_=""):
    return (f"<div class='stat'><div class='etiket'>{etiket}</div><div class='deger'>{deger}</div>"
            f"<div class='not'>{not_}</div></div>")


def calistir(durum, genislik, uzunluk, islem_fps, sure, guven, hassas, progress=gr.Progress()):
    if not durum:
        raise gr.Error("Önce bir video yükle ya da 'Örnek videoyla dene'ye bas.")
    eksik = [str(i + 1) for i, v in enumerate(durum) if len(v["noktalar"]) != 4]
    if eksik:
        raise gr.Error(f"Şu videolarda 4 köşe işaretlenmedi: {', '.join(eksik)}")
    if not genislik or not uzunluk or genislik <= 0 or uzunluk <= 0:
        raise gr.Error("Dikdörtgenin ölçüleri sıfırdan büyük olmalı.")
    klasor = os.path.join(CIKTI, time.strftime("%Y%m%d_%H%M%S"))
    girdiler = [VideoGirdi(v["yol"], v["noktalar"], ad=f"Video {i + 1}") for i, v in enumerate(durum)]
    progress(0, desc="Kişi tespit modeli yükleniyor")
    video, csv_yol, oz = isle(girdiler, float(genislik), float(uzunluk), klasor, islem_fps=float(islem_fps),
                              sure_s=float(sure), guven=float(guven), hassas=bool(hassas),
                              ilerleme=lambda p, m: progress(p, desc=m))
    statlar = ("<div class='statlar'>"
               + _stat("Farklı kişi", oz["toplam_kisi"], "video boyunca takip edilen")
               + _stat("Aynı anda en çok", oz["en_cok_kisi"], "alanda görülen kişi")
               + _stat("Ortalama", f"{oz['ort_kisi']:.1f}", "kare başına kişi")
               + _stat("İşlem süresi", f"{oz['sure_s']:.0f} s", f"{oz['kare']} kare işlendi")
               + "</div>")
    df = pd.DataFrame({"Zaman (s)": oz["zaman"], "Kişi sayısı": oz["sayilar"]})
    ymax = max(5, int(np.ceil(max(oz["sayilar"], default=0) * 1.15)))
    return (gr.update(visible=True), statlar, video, gr.update(value=df, y_lim=[0, ymax]), csv_yol)


def _linkler_html():
    li = "".join(f"<li><a href='{u}' target='_blank' rel='noopener'>{ad}</a><br>"
                 f"<span class='aciklama'>{a}</span></li>" for ad, u, a in ORNEK_LINKLER)
    return (f"<div class='linkler'><ol>{li}</ol>"
            "<p class='aciklama'>Hepsi Pexels'te ücretsiz (Pexels lisansı). Sayfadaki <b>Download</b> düğmesiyle "
            "720p ya da 1080p sürümünü indir; 4K gerekmez, işlemi yavaşlatır. İndirdiğin dosyayı yukarıdaki kutuya "
            "sürükle.</p></div>")


def arayuz():
    with gr.Blocks(title="Drone ile yaya takibi") as app:
        gr.HTML("""
        <div id='hero'>
          <h1>🛰️ Drone ile yaya takibi</h1>
          <p>Drone videosundaki kişileri bulur, yukarıdan bakan bir haritaya yerleştirir ve her birini numarasıyla
             takip eder. Her şey bu bilgisayarda çalışır, video dışarı gönderilmez.</p>
          <span class='pill'>YOLOv8 kişi tespiti</span><span class='pill'>SIFT + RANSAC görüntü hizalama</span>
          <span class='pill'>Kalman takibi</span><span class='pill'>Birden çok drone desteği</span>
        </div>""")
        with gr.Tab("🎥 Kendi videoların"):
            durum = gr.State([])
            with gr.Row(equal_height=False):
                with gr.Column(scale=5, min_width=360):
                    with gr.Column(elem_classes="kart"):
                        adim(1, "Video seç", "bir ya da birden çok")
                        dosyalar = gr.File(show_label=False, file_count="multiple", file_types=["video"],
                                           type="filepath", height=150)
                        ornek_btn = gr.Button("▶  Örnek videoyla dene (köşeler hazır)", elem_id="ornek-btn",
                                              visible=os.path.exists(ORNEK["yol"]), size="md")
                        with gr.Accordion("Ücretsiz drone videoları (indirip deneyebilirsin)", open=False):
                            gr.HTML(_linkler_html())
                    with gr.Column(elem_classes="kart"):
                        adim(2, "Zemine 4 köşe işaretle", "sağdaki resme tıkla")
                        gr.Markdown("Zeminde bir dikdörtgen seç (yaya geçidi, saha ya da otopark çizgisi) ve "
                                    "köşelerini **A → B → C → D** sırasıyla, çevresi boyunca tıkla.")
                        secim = gr.Dropdown(show_label=False, choices=[], container=False)
                        bilgi = gr.Markdown(_durum_metni([]))
                        with gr.Row():
                            geri = gr.Button("↶ Son köşeyi geri al", size="sm")
                            sifir = gr.Button("✕ Köşeleri sil", size="sm")
                    with gr.Column(elem_classes="kart"):
                        adim(3, "Dikdörtgenin ölçüleri", "metre, tahmin yeterli")
                        with gr.Row():
                            genislik = gr.Number(label="A → B", value=10, minimum=0.1)
                            uzunluk = gr.Number(label="B → C", value=10, minimum=0.1)
                        with gr.Accordion("Gelişmiş ayarlar", open=False):
                            islem_fps = gr.Slider(2, 10, value=5, step=1, label="Saniyede işlenecek kare",
                                                  info="Az = hızlı. Sonuç videosu her durumda akıcı oynar.")
                            sure = gr.Slider(5, 120, value=20, step=5, label="En fazla kaç saniye işlensin")
                            guven = gr.Slider(0.1, 0.8, value=0.35, step=0.05, label="Tespit güven eşiği",
                                              info="Düşük = daha çok kişi bulur ama yanlış tespit artar.")
                            hassas = gr.Checkbox(label="Küçük görünen kişiler için hassas tespit (daha yavaş)")
                    calis = gr.Button("4 · Çalıştır", variant="primary", elem_id="calis")
                    tahmin_md = gr.Markdown(elem_id="tahmin")
                with gr.Column(scale=8):
                    resim = gr.Image(label="İlk kare · köşeleri buraya tıkla", interactive=False, type="numpy",
                                     height=560, buttons=["fullscreen"])

            with gr.Column(visible=False) as sonuc_alani:
                gr.HTML("<div class='adim' style='margin-top:18px;font-size:20px'>Sonuç</div>")
                statlar = gr.HTML()
                sonuc_video = gr.Video(label="Solda video, sağda kuş bakışı harita", autoplay=True, loop=True,
                                       height=520)
                with gr.Row():
                    with gr.Column(scale=3):
                        grafik = gr.LinePlot(x="Zaman (s)", y="Kişi sayısı", title="Alandaki kişi sayısı (zamana göre)",
                                             height=260, show_label=False)
                    with gr.Column(scale=1):
                        csv_dosya = gr.File(label="Kişi konumları (CSV, metre)")

            dosyalar.upload(yukle, dosyalar, [durum, secim, resim, bilgi])
            dosyalar.clear(lambda: ([], gr.update(choices=[], value=None), None, _durum_metni([])), None,
                           [durum, secim, resim, bilgi])
            ornek_btn.click(ornek_yukle, None, [dosyalar, durum, secim, resim, bilgi, genislik, uzunluk])
            secim.change(goster, [durum, secim], resim)
            resim.select(tikla, [durum, secim], [resim, bilgi])
            geri.click(geri_al, [durum, secim], [resim, bilgi])
            sifir.click(sifirla, [durum, secim], [resim, bilgi])
            for bilesen in (islem_fps, sure, bilgi):
                bilesen.change(tahmin, [durum, islem_fps, sure], tahmin_md)
            app.load(tahmin, [durum, islem_fps, sure], tahmin_md)
            # Islem dakikalar surebilir: dugme hemen kilitlenir, ilerleme cubugu buyuk resmin ustunde gorunur,
            # bitince sayfa sonuclara kayar.
            calis.click(lambda: gr.update(interactive=False, value="⏳ İşleniyor… (ilerleme resmin üstünde)"),
                        None, calis) \
                .then(calistir, [durum, genislik, uzunluk, islem_fps, sure, guven, hassas],
                      [sonuc_alani, statlar, sonuc_video, grafik, csv_dosya], show_progress_on=[resim]) \
                .then(lambda: gr.update(interactive=True, value="4 · Çalıştır"), None, calis) \
                .then(None, None, None,
                      js="() => document.querySelector('.statlar')?.scrollIntoView({behavior: 'smooth'})")

        with gr.Tab("🧪 Simülasyon demosu"):
            gr.HTML("""<div class='adimlar'>
              <div class='kutu'><b>Sahne</b><span>Deneylerdeki simülasyon: 8 drone, 40 kişi ve ortada
                büyük bir kolon.</span></div>
              <div class='kutu'><b>Solda</b><span>İki drone'un görüntüsü ve tespit kutuları.</span></div>
              <div class='kutu'><b>Sağda</b><span>Kuş bakışı harita. Yeşil halka kişinin gerçek yeri, renkli nokta
                sistemin bulduğu yer, numara takip kimliği, çizgi son birkaç saniyelik yolu.</span></div>
              <div class='kutu'><b>Turuncu halka</b><span>Ağın zayıf gördüğü, ama takip orada beklediği için
                kaybedilmeyen kişi (iki aşamalı takip).</span></div>
            </div>""")
            if os.path.exists(DEMO_VIDEO):
                gr.Video(DEMO_VIDEO, label="Simülasyon demosu (önerilen yöntem: gövde bilgisi + iki aşamalı takip)", autoplay=False, loop=True,
                         height=560)
            else:
                gr.Markdown("Demo videosu bulunamadı. Üretmek için: `py kod/demo.py --sessiz`")

        with gr.Tab("💡 Nasıl çalışır?"):
            gr.HTML("""<div class='adimlar'>
              <div class='kutu'><b>1 · Kalibrasyon</b><span>İşaretlediğin 4 köşe ve ölçülerden, görüntüdeki bir
                noktanın zeminde nereye denk geldiğini veren dönüşüm (homografi) hesaplanır.</span></div>
              <div class='kutu'><b>2 · Görüntü hizalama</b><span>Drone kıpırdadıkça her kare SIFT noktaları ve RANSAC
                ile ilk kareye hizalanır. Videodaki sarı alanın zeminde sabit kalması bunun çalıştığını gösterir.
                </span></div>
              <div class='kutu'><b>3 · Kişi tespiti</b><span>YOLOv8 her işlenen karede kişileri bulur. Kutunun alt
                ortası (ayaklar) zemine taşınır.</span></div>
              <div class='kutu'><b>4 · Birleştirme</b><span>Birden çok video varsa zeminde 1 m'den yakın noktalar
                aynı kişi sayılır.</span></div>
              <div class='kutu'><b>5 · Takip</b><span>Kalman filtresi ve Macar algoritması kişilere kareden kareye
                aynı numarayı verir.</span></div>
              <div class='kutu'><b>6 · Akıcı video</b><span>İşlenen kareler arasına gerçek video kareleri konur;
                kutular ve noktalar arada kaydırılır. Video bu sayede saniyede 15 kare oynar.</span></div>
            </div>
            <p style='margin-top:14px;color:var(--body-text-color-subdued);font-size:13.5px'>Not: Simülasyon
            demosundaki birleştirme ağı ve iki aşamalı takibin ayarları simüle edilmiş 8 drone için hazırlandı.
            Gerçek videolarda geometrik birleştirme ve tek aşamalı Kalman + Macar takibi kullanılır.</p>""")
    return app


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Drone ile yaya takibi web arayuzu")
    ap.add_argument("--share", action="store_true", help="herkese acik gecici link (Colab icin gerekli)")
    ap.add_argument("--port", type=int, default=7860)
    arg = ap.parse_args()
    tema = gr.themes.Soft(primary_hue="blue", neutral_hue="slate", radius_size="lg",
                          font=["Segoe UI", "system-ui", "sans-serif"])
    arayuz().queue().launch(inbrowser=not arg.share and os.environ.get("TARAYICI_ACMA") != "1",
                            share=arg.share, server_port=arg.port, theme=tema, css=CSS, js=KOYU_TEMA_JS,
                            allowed_paths=[os.path.join(ROOT, "sonuclar"), ORNEK_KLASOR])
