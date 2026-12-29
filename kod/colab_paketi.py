"""Google Drive + Colab icin hazir klasor uretir: drone_takip_colab/ (ve .zip'i).

Calistirma (proje klasorunde):
  py kod/colab_paketi.py
Uretilen drone_takip_colab klasoru Drive'a yuklenir, icindeki Drone_Takip_Colab.ipynb Colab'da acilir.
"""
from __future__ import annotations

import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AD = "drone_takip_colab"
HEDEF = os.path.join(ROOT, AD)

DOSYALAR = [
    ("kod/gercek_video.py", True), ("kod/uygulama.py", True), ("kod/takip.py", True),
    ("veri/ornek_videolar/kavsak_720p.mp4", False),   # hazir ornek (Pexels, ucretsiz lisans)
    ("veri/modeller/yolov8n.pt", False),              # yoksa Colab'da kendiliginden iner
    ("sonuclar/demo_onerilen.mp4", False),                   # arayuzdeki simulasyon sekmesi icin
]


def md(*satirlar):
    return {"cell_type": "markdown", "metadata": {}, "source": "\n".join(satirlar)}


def kod(*satirlar):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": "\n".join(satirlar)}


HUCRELER = [
    md("# 🛰️ Drone ile yaya takibi (Colab)",
       "",
       "Drone videosundaki kişileri bulur, yukarıdan bakan bir haritaya yerleştirir ve her birini numarasıyla "
       "takip eder. Colab'ın ücretsiz GPU'sunda çalışır.",
       "",
       "**Hazırlık (bir kez):**",
       "1. `drone_takip_colab` klasörünü Google Drive'da **Drive'ım** içine yükle (klasörü sürükleyip bırak).",
       "2. Drive'da bu defteri (`Drone_Takip_Colab.ipynb`) çift tıkla, **Google Colaboratory** ile aç.",
       "3. Menüden **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seç.",
       "",
       "Sonra hücreleri yukarıdan aşağı sırayla çalıştır (hücrenin solundaki ▶ ya da Shift+Enter)."),
    md("## 1. GPU var mı?"),
    kod("import torch",
        "if torch.cuda.is_available():",
        "    print('GPU hazır:', torch.cuda.get_device_name(0))",
        "else:",
        "    print('GPU YOK. Çalışma zamanı > Çalışma zamanı türünü değiştir > T4 GPU seç. '",
        "          '(CPU ile de çalışır ama çok yavaştır.)')"),
    md("## 2. Drive'ı bağla ve proje klasörüne geç",
       "İzin penceresi açılırsa hesabını seçip izin ver."),
    kod("from google.colab import drive",
        "drive.mount('/content/drive')",
        "",
        "import glob, os",
        f"PROJE = '/content/drive/MyDrive/{AD}'",
        "if not os.path.exists(PROJE):",
        f"    bulunan = glob.glob('/content/drive/MyDrive/**/{AD}', recursive=True)",
        f"    assert bulunan, \"Drive'da '{AD}' klasörü bulunamadı. Önce klasörü Drive'ım içine yükle.\"",
        "    PROJE = bulunan[0]",
        "os.chdir(PROJE)",
        "print('Proje klasörü:', PROJE)",
        "!ls"),
    md("## 3. Gerekli paketleri kur (1-2 dakika)"),
    kod("!pip -q install ultralytics gradio",
        "print('Kurulum tamam.')"),
    md("---",
       "## Yol A: Web arayüzü (önerilen)",
       "Aşağıdaki hücre çalışınca **`https://....gradio.live`** ile biten bir link çıkar. Ona tıkla; uygulama yeni "
       "sekmede açılır.",
       "",
       "- **▶ Örnek videoyla dene** düğmesi hazır videoyu köşeleriyle birlikte yükler; doğrudan **Çalıştır**'a "
       "basabilirsin.",
       "- Kendi videonu kutuya sürükle, ilk karede zemindeki bir dikdörtgenin 4 köşesini A → B → C → D sırasıyla "
       "tıkla, ölçüleri yaz ve **Çalıştır**'a bas.",
       "- Hücre çalıştığı sürece uygulama açık kalır. Kapatmak için hücrenin solundaki ■ düğmesine bas.",
       f"- Sonuçlar Drive'da `{AD}/sonuclar/uygulama/` klasörüne kaydedilir."),
    kod("!python kod/uygulama.py --share"),
    md("---",
       "## Yol B: Komutla çalıştırma (arayüzsüz)",
       f"Kendi videolarını Drive'da `{AD}/videolar/` klasörüne koy.",
       "",
       "**B1.** Videoyu seç. İlk kare piksel ızgarasıyla gösterilir; zemindeki bir dikdörtgenin köşe koordinatlarını "
       "(x, y) buradan oku. Sarı sayılar piksel değeridir."),
    kod("VIDEO = 'veri/ornek_videolar/kavsak_720p.mp4'   # kendi videon için örnek: 'videolar/benim_videom.mp4'",
        "",
        "print('videolar/ klasöründekiler:', os.listdir('videolar'))",
        "!python kod/gercek_video.py --video \"$VIDEO\" --ilk-kare ilk_kare.png",
        "from IPython.display import Image, display",
        "display(Image('ilk_kare.png', width=1100))"),
    md("**B2.** Köşeleri ve ölçüleri yazıp çalıştır. Köşeler A B C D sırasıyla, dikdörtgenin çevresi boyunca "
       "verilir. Aşağıdaki değerler hazır örnek video içindir."),
    kod("NOKTALAR = '432,125 885,121 1000,310 310,312'   # A B C D, her biri x,y",
        "GEN, UZUN = 10, 5        # A->B ve B->C kenarları, metre (tahmin yeterli)",
        "FPS, SURE = 5, 20        # saniyede işlenecek kare, en fazla kaç saniye",
        "CIKTI = 'sonuclar/komut_deneme'",
        "",
        "!python kod/gercek_video.py --video \"$VIDEO\" --noktalar \"$NOKTALAR\" --gen $GEN --uzun $UZUN "
        "--fps $FPS --sure $SURE --cikti \"$CIKTI\""),
    md("**B3.** Sonucu göster: video, kişi sayısı grafiği ve kişi konumları tablosu."),
    kod("import base64, glob",
        "import pandas as pd",
        "import matplotlib.pyplot as plt",
        "from IPython.display import HTML",
        "",
        "yol = sorted(glob.glob(f'{CIKTI}/sonuc.*'))[0]",
        "tip = 'webm' if yol.endswith('.webm') else 'mp4'",
        "veri = base64.b64encode(open(yol, 'rb').read()).decode()",
        "display(HTML(f'<video width=\"100%\" controls autoplay loop muted src=\"data:video/{tip};base64,{veri}\">'",
        "             '</video>'))",
        "",
        "iz = pd.read_csv(f'{CIKTI}/izler.csv')",
        "sayi = iz.groupby('zaman_s').size()",
        "fig, ax = plt.subplots(figsize=(10, 3))",
        "ax.plot(sayi.index, sayi.values, color='#257de0', lw=2)",
        "ax.set_ylim(0, max(5, sayi.max() * 1.15)); ax.set_xlabel('Zaman (s)'); ax.set_ylabel('Kişi sayısı')",
        "ax.set_title('Alandaki kişi sayısı (zamana göre)', loc='left'); ax.grid(alpha=.3)",
        "for k in ('top', 'right'): ax.spines[k].set_visible(False)",
        "plt.show()",
        "print('Toplam farklı kişi:', iz['kisi_no'].nunique())",
        "iz.head(10)"),
    md("**Birden çok drone videosu** (aynı yeri aynı anda çekmiş olmalı): her video için ayrı `--video` ve "
       "`--noktalar` ver. Köşeler her videoda zemindeki **aynı** dikdörtgenin köşeleri olmalı.",
       "```",
       "!python kod/gercek_video.py --video videolar/drone1.mp4 --noktalar \"x,y x,y x,y x,y\" \\",
       "                            --video videolar/drone2.mp4 --noktalar \"x,y x,y x,y x,y\" --gen 10 --uzun 5",
       "```",
       "Tüm seçenekler için: `!python kod/gercek_video.py --help`"),
]

BENIOKU = f"""DRONE ILE YAYA TAKIBI - COLAB PAKETI
====================================

1) Bu klasoru ({AD}) Google Drive'da "Drive'im" icine yukle (klasoru surukle-birak).
2) Drive'da Drone_Takip_Colab.ipynb dosyasini cift tikla -> Google Colaboratory ile ac.
3) Colab menusu: Calisma zamani -> Calisma zamani turunu degistir -> T4 GPU.
4) Hucreleri yukaridan asagi sirayla calistir.
   - Yol A: web arayuzu. Cikan https://....gradio.live linkine tikla.
   - Yol B: komutla calistirma (arayuzsuz).

Kendi videolarini videolar/ klasorune koyabilirsin. Sonuclar sonuclar/ klasorune kaydedilir.
Ornek video: Pexels (ucretsiz lisans), https://www.pexels.com/video/41133259/
"""


def main():
    if os.path.exists(HEDEF):
        shutil.rmtree(HEDEF)
    for yol, zorunlu in DOSYALAR:
        kaynak = os.path.join(ROOT, yol)
        if not os.path.exists(kaynak):
            if zorunlu:
                raise SystemExit(f"Eksik dosya: {yol}")
            print("atlandi (yok):", yol)
            continue
        os.makedirs(os.path.dirname(os.path.join(HEDEF, yol)), exist_ok=True)
        shutil.copy2(kaynak, os.path.join(HEDEF, yol))
    os.makedirs(os.path.join(HEDEF, "videolar"), exist_ok=True)
    with open(os.path.join(HEDEF, "videolar", "KENDI_VIDEOLARINI_BURAYA_KOY.txt"), "w", encoding="utf-8") as f:
        f.write("Drone videolarini (mp4, mov) bu klasore koy.\n")
    os.makedirs(os.path.join(HEDEF, "sonuclar"), exist_ok=True)
    defter = {"cells": HUCRELER, "metadata": {
        "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 0}
    with open(os.path.join(HEDEF, "Drone_Takip_Colab.ipynb"), "w", encoding="utf-8") as f:
        json.dump(defter, f, ensure_ascii=False, indent=1)
    with open(os.path.join(HEDEF, "BENIOKU.txt"), "w", encoding="utf-8") as f:
        f.write(BENIOKU)
    zip_yol = shutil.make_archive(HEDEF, "zip", ROOT, AD)
    boyut = sum(os.path.getsize(os.path.join(d, x)) for d, _, fs in os.walk(HEDEF) for x in fs) / 1e6
    print(f"Hazir: {HEDEF}  ({boyut:.0f} MB)")
    print(f"Zip  : {zip_yol}")


if __name__ == "__main__":
    main()
