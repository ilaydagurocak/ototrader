# Ototrader

BTC ve ETH için günlük çalışan, trend takibi + volatilite hedeflemeye dayalı bir alım-satım modeli. Model; araştırma altyapısı, istatistiksel doğrulama paketi ve sanal işlem (paper trading) botuyla birlikte geliyor.

**Durum:** Model geliştirme dönemindeki testleri geçti. Sıradaki adımlar: kilitli test (bir kez), ardından 1–2 ay sanal işlem. **Gerçek para modu bilerek yok.**

---

## Önce dürüst beklenti

Hiçbir model piyasayı "tamamen doğru" tahmin edemez. Bu projede kısa vadeli yönü tahmin etmeye çalışan modeller denendi ve işe yaramadı (Aşama 1). Bu model başka bir şey yapıyor: **büyük düşüş dönemlerinin büyük kısmından kaçıyor ve yükseliş trendlerinde piyasada kalıyor.**

Bunun bedeli var. Güçlü boğa yıllarında coin'i alıp beklemenin (Al-Tut) gerisinde kalıyor. Karşılığında 2018 ve 2022 gibi yıllarda −%70–80 yerine −%15–22 kaybediyor. Yani **daha az kazanç, çok daha az acı.**

## Model

Her gün kapanışta (00:00 UTC = 03:00 İstanbul) her coin için:

1. **7 trend oyu sayılır.** Her oy 0 ya da 1.
   - *Momentum:* Fiyat 10, 20, 40, 80 ve 160 gün önceki seviyesinin üstünde mi?
   - *Kırılım:* Son 20 günün zirvesi kırıldıysa al, son 10 günün dibi kırıldıysa sat. Aynısının 55/20 günlük versiyonu.

   Trend sinyali, "evet" diyen oyların oranıdır (0, 1/7, …, 1). Birçok bakış süresinin ortalaması alındığı için tek bir şanslı parametreye bağlı değil.
2. **Volatilite hedefleme.** Coin'in son 30 günlük volatilitesi yıllık %40'ı aşarsa pozisyon orantılı olarak küçülür. Pozisyon hiçbir zaman 1'i geçmez: spot işlem, kaldıraç yok.
3. **Bant.** Pozisyon ancak hedef 10 puandan fazla değiştiğinde güncellenir. Tam çıkış her zaman yapılır.
4. **Portföy.** Her coin başlangıç sermayesinin eşit bir payıyla, ayrı ayrı yönetilir.

Tek bir kaynak dosyası var: `ototrader/model.py`. Backtest, doğrulama ve sanal işlem botu aynı kodu çağırır.

## Sonuçlar — geliştirme dönemi (2024 sonuna kadar)

> 2025-01-01 sonrası **kilitli test dönemi**. Geliştirme sırasında bu döneme hiç bakılmadı.

**BTC + ETH portföyü, Coin Metrics günlük verisi, 2016-02 → 2024-12 (8.9 yıl), işlem başına %0.15 maliyet:**

| | Model | Al-Tut |
|---|---|---|
| Yıllık getiri (CAGR) | +57.0% | +95.4% |
| Sharpe oranı | **1.83** | 1.22 |
| Maksimum düşüş | **−32.4%** | −91.8% |
| Yıllık volatilite | 26.6% | 84.3% |
| Calmar (getiri / düşüş) | **1.76** | 1.04 |
| Yıllık maliyet yükü | 1.5% | 0.0% |

| Yıl | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---|---|---|---|---|---|---|---|---|
| Model | +59% | +353% | **−14%** | +61% | +124% | +48% | **−22%** | +45% | +45% |
| Al-Tut | +79% | +4132% | −80% | +26% | +398% | +275% | −67% | +102% | +62% |

**Şans mı, gerçek mi?**

- **Bootstrap testi:** Sharpe farkı +0.61, %95 güven aralığı [+0.18, +1.06], p = 0.004.
- **Stres testleri:** 1–2 gün gecikmeli işlemde ve 2–3 kat maliyette de Al-Tut'u geçiyor.
- **Hassasiyet:** 13 parametre varyantının 13'ü de Al-Tut'u geçiyor (bakış süreleri ×0.5–×2, hedef volatilite, bant, sadece momentum, sadece kırılım).
- **Ek coinler:** Model bu coinlerde geliştirilmedi. Düşüşü 8 coinin 8'inde azalttı, Sharpe'ı 8 coinin 4'ünde yükseltti (LTC, DOGE, XLM, ADA).
- **Deflated Sharpe:** ~100 deneme hesaba katıldığında sonucun gerçek olma olasılığı %95.7 (orta varsayım).

**Sınırda olan nokta:** Sadece Binance verisinin kapsadığı 2018-03 → 2024-12 dönemine bakıldığında (6.8 yıl) model yine Al-Tut'u açıkça geçiyor. Sharpe 1.29'a karşı 0.73, düşüş −%32'ye karşı −%81, CAGR %34'e karşı %30. Ama deflated Sharpe %53'e düşüyor. 7 yıllık veri, denediğimiz her şeyin şans payını telafi edecek kadar uzun değil. **Kanıt güçlü ama ezici değil.** Kilitli test ve sanal işlem bu yüzden şart.

## Hızlı başlangıç

```bash
cd ototrader_v3
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

**1. Veriyi indir**
```bash
python download_data.py --symbol BTC/USDT ETH/USDT --timeframe 1d --start 2017-08-01
python download_data.py --source coinmetrics --symbol BTC/USDT ETH/USDT
```

**2. Doğrula (geliştirme dönemi).** Her biri `results/` altına bir `rapor.html` bırakır.
```bash
python validate_model.py --source coinmetrics
python validate_model.py                       # Binance verisiyle
```
Ek coinlerle sağlamlık testi için önce indir, sonra `--extra` ekle:
```bash
python download_data.py --source coinmetrics --symbol LTC/USDT XRP/USDT ADA/USDT DOGE/USDT
python validate_model.py --source coinmetrics --extra LTC/USDT XRP/USDT ADA/USDT DOGE/USDT
```

**3. Kilitli test — BİR KEZ.** Hiçbir şey değiştirmeden, sadece bir kez çalıştır:
```bash
python validate_model.py --final
```
Bu test 2025-01-01'den bugüne kadarki dönemi değerlendirir. Yaklaşık 2 yıl olduğu için kesin kanıt veremez. Amacı, modelin bu dönemde çöküp çökmediğini görmek.

**4. Sanal işlem (1–2 ay)**
```bash
python paper_trader.py init --capital 10000
python paper_trader.py run       # her gün 03:00'ten sonra bir kez
python paper_trader.py status
python paper_trader.py report    # aynı günlerin backtest'iyle karşılaştır
python paper_trader.py stop      # acil durdurma: her şeyi sanal olarak sat
```
`run` her çalıştığında hangi oyun ne dediğini, hedef pozisyonu ve yaptığı sanal işlemi yazar. Aynı gün için iki kez çalıştırmak zararsızdır. Veri eski ya da bozuksa (günde %50'den fazla hareket gibi) işlem yapmayı reddeder.

Otomatik çalıştırmak istersen terminalde `crontab -e` yaz ve şu satırı ekle (yolu kendi klasörünle değiştir):
```
5 3 * * * cd "/Users/KULLANICI/…/ototrader_v3" && ./.venv/bin/python paper_trader.py run >> paper/cron.log 2>&1
```
Mac uykudaysa o gün atlanır. Sabah elle `run` çalıştırmak da yeterli.

## Gerçek paraya geçiş koşulları

Gerçek para modu kodda bilerek yok. Eklenmesi için hepsi sağlanmalı:

1. Kilitli test geçildi (`--final`, bir kez).
2. En az 60 gün sanal işlem yapıldı ve `report` çıktısında ortalama mutlak fark %2'nin altında.
3. Kaybedilmesi göze alınabilecek küçük bir tutarla başlanır.

## Araştırma geçmişi

| Aşama | Ne denendi | Sonuç |
|---|---|---|
| 1 | Saatlik / 4 saatlik mumlarda ML ile yön tahmini (LogReg, GBM) | 4 saatlik ufukta gerçek ama maliyetin üçte biri kadar bir sinyal var. 24 saatte sinyal yok. |
| 2 | Yavaş trend kuralları, BTC + ETH | Trend kuralları umut verici. ML ile 7 günlük yön tahmini başarısız. |
| 3 | 29 parametre ayarı × 2 coin, 15 coin, gecikme, maliyet, portföy | Etki tek bir parametreye bağlı değil. Bu bulgulardan bugünkü model kuruldu. |

Toplam ~80 deneme yapıldı. Deflated Sharpe, ihtiyatlı olmak için 100 deneme üzerinden hesaplanıyor. Eski araçlar duruyor: `run_experiment.py`, `analyze_signal.py`, `run_trend.py`.

## Nasıl doğruluyoruz

- **Sızıntı yok:** Her hesap yalnızca o güne kadarki veriyi kullanır. Bunu testler doğrular (`tests/`).
- **Kilitli dönem:** 2025-01-01 sonrası geliştirmede hiç yüklenmez. İkinci kez çalıştırılırsa program uyarır.
- **Bootstrap:** Getiriler, günler arasındaki bağı koruyan bloklarla 2.000 kez yeniden örneklenir.
- **Deflated Sharpe:** Çok deneme yapınca en iyisinin şansla iyi görünmesi düzeltilir (Bailey & López de Prado, 2014).
- **Stres ve hassasiyet:** Gecikme, maliyet ve parametre değişiklikleri sınanır.
- **Bot = backtest:** Sanal işlem botu ile backtest aynı `rebalance` fonksiyonunu kullanır. Test, 200 günlük gün gün çalıştırmada ikisinin birebir aynı sonucu verdiğini doğrular.

## Klasör yapısı

```
ototrader/
  model.py        ★ model (tek kaynak)
  portfolio.py    nakit + coin miktarı takip eden simülatör, rebalance
  validation.py   Sharpe, bootstrap, deflated Sharpe, yıllık getiri
  paper.py        sanal işlem motoru (durum, güvenlik kontrolleri, durdurma)
  livefeed.py     canlı fiyat (ccxt) ve test için geçmiş veri akışı
  coinmetrics.py  Coin Metrics günlük verisi
  htmlreport.py   HTML rapor
  data.py, features.py, trend.py, strategies.py, walkforward.py, backtest.py, report.py   (Aşama 1–2)
validate_model.py   paper_trader.py   download_data.py
run_experiment.py   analyze_signal.py   run_trend.py
tests/
```

## Bilinen sınırlamalar

- **Boğa piyasasında geride kalır.** Volatilite hedefleme yüzünden ortalama pozisyon 1'in altında.
- **Kısa kilitli test.** Yaklaşık 2 yıllık kilitli test kesin bir yargı veremez.
- **Fiyat farkı.** Coin Metrics günlük referans fiyatı ile Binance kapanış fiyatı arasında küçük farklar var. İşlemler kapanış fiyatından yapılmış sayılıyor.
- **Hayatta kalma yanlılığı.** Ek coin testi bugün hâlâ var olan coinlerle yapıldı.
- **Rejim değişikliği.** Geçmişte işe yarayan trend davranışı gelecekte zayıflayabilir.
- **Vergi ve stopaj** hesaba katılmıyor.

> Bu proje eğitim ve araştırma amaçlıdır, yatırım tavsiyesi değildir.
