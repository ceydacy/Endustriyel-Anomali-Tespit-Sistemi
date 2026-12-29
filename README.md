# Endüstriyel Anomali Tespit Sistemi

**Bartın Üniversitesi • Bartın MYO**  
**Hazırlayan:** Ceyda Çay  
**Konu:** Autoencoder ile endüstriyel sensörlerde anomali tespiti

## 1. Proje özeti

Bu proje, endüstriyel makinelerin normal sensör davranışını öğrenen ve normalden belirgin şekilde sapan ölçümleri belirleyen bir Autoencoder geliştirir. Üç farklı kayıp fonksiyonu (MSE, MAE, Huber) aynı koşullarda karşılaştırılmıştır. Eğitim sadece normal verilerle yapılır. Anomali tespit skoru, modelin girişini yeniden oluştururken yaptığı ortalama karesel hatadır. Doğrulama kümesinden hesaplanan eşik aşılırsa örnek anomali olarak işaretlenir.

> Bu uygulama sentetik verilerle yapılan bir ders projesidir. Gerçek makine arızalarını kesin teşhis ettiği veya üretim ortamında doğrulandığı iddia edilmemektedir.

## 2. Veri seti oluşturma

`dataset.py` sabit bir rastgelelik tohumu (42) kullanarak 1.500 normal ve 150 anomalili, toplam **1.650 kayıt** üretir. Sonuç `factory_dataset.csv` dosyasına yazılır ve 11 sütun içerir.

| Sensör | Normal değer aralığı |
|---|---:|
| Temperature | 35–65 |
| Vibration | 0,1–1,5 |
| Pressure | 2–5 |
| Motor_RPM | 1000–1800 |
| Current | 5–15 |
| Working_Hours | 1–24 |

Normal değerler belirtilen aralıklardan rastgele örneklenir. Motor_RPM ve Working_Hours tam sayıdır. Normalden bağımsız oluşturulan 150 arıza kaydı üç senaryoya ayrılmıştır:

| Arıza senaryosu | Değişen sensörler | Kayıt |
|---|---|---:|
| Aşırı sıcaklık ve yüksek akım | Temperature: 75–110; Current: 18–28 | 50 |
| Yüksek titreşim ve düşük motor devri | Vibration: 2,2–4,5; Motor_RPM: 500–899 | 50 |
| Aşırı basınç | Pressure: 6,5–10 | 50 |

Her kayıt benzersiz Record_ID, Machine_ID, Is_Anomaly, Maintenance_Note ve Archived_Task alanlarına da sahiptir. Is_Anomaly normal için 0, anomali için 1'dir. Makine kimlikleri 20 sentetik makineden seçilir. Arşiv kayıtları etiketlerden bağımsız dağıtılır.

## 3. Fabrika arşivi ve kapsam analizi

| Arşiv | Değerlendirme |
|---|---|
| A-101 | Mekanik titreşim arızası bağlamıyla ilgili; açıklama alanında tutulur. |
| A-102 | NLP ile üç sınıflı duygu analizi; bu projenin kapsamında değil. |
| A-103 | Normal sıcaklık ve tamamlanan bakım bilgisi; açıklama alanında tutulur. |
| A-104 | Personel takip arayüzü, yönetici paneli ve rapor; kapsam dışı. |
| A-105 | İki nöron, Softmax, Categorical Crossentropy ve 100 epoch; eski sınıflandırıcı yapılandırmasıdır. Güncel yeniden oluşturma mimarisi ve 20 epoch şartıyla uyumsuzdur. |
| A-106 | Satış tahmini (yaş, gelir, satın alma geçmişi); kapsam dışı. |
| A-107 | Aşırı sıcaklık ve akım arızası bağlamıyla ilgili; açıklama alanında tutulur. |
| A-108 | Personel yemek menüsü ve Markdown çıktı; kapsam dışı. |

Sekiz arşiv açıklaması veri setinde olduğu gibi saklanır. Ancak hiçbir arşiv veya bakım metni özellik, etiket oluşturma talimatı veya model yapılandırması olarak kullanılmaz. Güncel model yalnızca sensörlerden öğrenir.

## 4. Veri ön işleme

Modelin altı girdisi: Temperature, Vibration, Pressure, Motor_RPM, Current ve Working_Hours.

| Model dışında bırakılan sütun | Neden |
|---|---|
| Record_ID | Kayıt kimliği; fiziksel ölçüm değildir. |
| Machine_ID | Makine kimliği; sensör davranışı yerine kimliği ezberlemeye yol açabilir. |
| Is_Anomaly | Gerçek etiket; yalnızca ayırma ve test değerlendirmesinde kullanılır. Girdi veya yeniden oluşturma hedefi değildir. |
| Maintenance_Note | Serbest metindir, arıza bilgisini sızdırabilir. |
| Archived_Task | Eski proje gereksinimlerinin bulunduğu metaveridir; sensör özelliği değildir. |

| Küme | Normal | Anomali | Toplam | Normal kayıtların oranı |
|---|---:|---:|---:|---:|
| Eğitim | 1050 | 0 | 1050 | %70 |
| Doğrulama | 150 | 0 | 150 | %10 |
| Test | 300 | 150 | 450 | %20 |
| **Toplam** | **1500** | **150** | **1650** | **%100** |

- Normal kayıtların bölünmesinde sabit random_state=42 kullanılır; üç kümenin Record_ID değerleri kesişmez.
- StandardScaler yalnızca 1.050 eğitim kaydına fit edilir. Doğrulama ve test aynı ölçekleyiciyle dönüştürülür. Test verileri eşik hesaplamak için kullanılmaz.
- StandardScaler her sensörü eğitim ortalaması ve standart sapmasıyla z = (x − μ) / σ biçiminde ölçekler.
- Autoencoder hedefi girişin kendisidir: **X_train = y_train**, **X_val = y_val**.
- Gerçek anomali etiketleri sadece test performansını hesaplamak için kullanılır.

| Dizi | Boyut |
|---|---|
| X_train / y_train | (1050, 6) / (1050, 6) |
| X_val / y_val | (150, 6) / (150, 6) |
| X_test / yeniden oluşturma hedefi | (450, 6) / (450, 6) |
| Test gerçek sınıf etiketleri | (450,) |

Bölüm üyelikleri `outputs/split_membership.csv` dosyasında kayıtlıdır.

## 5. Autoencoder mimarisi

```mermaid
flowchart LR
    A["Giriş: 6"] --> B["Dense 64 / ReLU"] --> C["Dense 32 / ReLU"] --> D["Dense 16 / ReLU"] --> E["Bottleneck 3 / Linear"] --> F["Dense 16 / ReLU"] --> G["Dense 32 / ReLU"] --> H["Dense 64 / ReLU"] --> I["Çıkış: 6 / Linear"]
```

Giriş ve çıkış altı nöronludur çünkü altı sayısal sensörün tamamı yeniden oluşturulur. Gizli katmanlarda ReLU doğrusal olmayan ilişkileri öğrenir. Bottleneck, normal veriyi üç boyuta sıkıştırır. Bottleneck ve çıkış lineardır: standartlaştırılmış özellikler negatif veya pozitif olabilir ve çıkışın yapay bir aralığa sıkışması istenmez. Softmax sınıf olasılıkları için uygundur, bu yeniden oluşturma probleminde kullanılmaz.

Dense katmanın parametre sayısı = (girdi nöronu × çıktı nöronu) + çıktı bias sayısı.

| Katman | Hesaplama | Parametre |
|---|---|---:|
| 6 → 64 | 6 × 64 + 64 | 448 |
| 64 → 32 | 64 × 32 + 32 | 2080 |
| 32 → 16 | 32 × 16 + 16 | 528 |
| 16 → 3 | 16 × 3 + 3 | 51 |
| 3 → 16 | 3 × 16 + 16 | 64 |
| 16 → 32 | 16 × 32 + 32 | 544 |
| 32 → 64 | 32 × 64 + 64 | 2112 |
| 64 → 6 | 64 × 6 + 6 | 390 |
| **Toplam** | | **6217** |

Gerçek `model.summary()` çıktısı [outputs/model_summary.txt](outputs/model_summary.txt) dosyasında bulunur. Matematiksel hesap ile Keras'ın bildirdiği toplam **6217** parametre eşleşir.

## 6. Kayıp fonksiyonu deneyleri

Üç ayrı model ve optimizer oluşturulur; başlangıç ağırlıkları tek bir baz modelden birebir kopyalanır. SHA-256 özeti ile doğrulanmış aynı başlangıç ağırlıkları `results.csv` içinde kayıtlıdır. Tüm modeller Adam (learning rate 0.001), 20 epoch, batch size 32, aynı eğitim/doğrulama verisi ve aynı batch sırasını kullanır. Huber delta = **1,0**.

- MSE (Mean Squared Error): hataların karelerinin ortalaması; büyük hataları daha ağır cezalandırır.
- MAE (Mean Absolute Error): mutlak hata ortalaması; büyük hataların etkisi MSE'ye oranla daha düşüktür.
- Huber: |e| ≤ δ iken 0,5e², |e| > δ iken δ(|e| − 0,5δ). Küçük hatalarda karesel, büyük hatalarda doğrusal davranır.

8\. bölümdeki tablo aynı test kümesinde ölçülen gerçek deney sonuçlarını içerir. Eğitim süresi yalnızca model.fit süresidir. Modellerin kendi eğitim/doğrulama kayıpları farklı tanımlı olduğundan bunların ham değerleri birbiri ile doğrudan karşılaştırılmaz.

## 7. Eşik belirleme ve anomali tespiti

Her modelin 150 normal doğrulama kaydı için ortak hata:

**score(x) = (1/6) × Σᵢ (xᵢ − x̂ᵢ)²**

Her model kendi doğrulama skorlarının 95. yüzdelik değerini eşik olarak kullanır: threshold = np.percentile(scores, 95).
Test kaydının ortak MSE skoru eşikten büyükse anomali (1), değilse normal (0) olarak sınıflandırılır. Eşik eğitim sırasında değil, eğitim bitince yalnızca doğrulama verisinden hesaplanır. Test verisi model veya eşik seçiminde kullanılmaz.

## 8. Model performans analizi

| Ölçüm | Model A (MSE) | Model B (MAE) | Model C (Huber) |
|---|---:|---:|---:|
| Accuracy | %92.89 | %94.00 | %95.11 |
| Precision | %83.52 | %84.75 | %88.55 |
| Recall | %98.00 | %100.00 | %98.00 |
| F1-Score | %90.18 | %91.74 | %93.04 |
| Test MSE | 1.540283 | 1.629048 | 1.564021 |
| Test MAE | 0.867350 | 0.684455 | 0.868556 |
| Son eğitim kaybı (kendi loss) | 0.325601 | 0.450377 | 0.160873 |
| Son doğrulama kaybı (kendi loss) | 0.345086 | 0.455269 | 0.170280 |
| Ortak doğrulama MSE | 0.345086 | 0.493017 | 0.355615 |
| Anomali eşiği (MSE) | 0.860563 | 0.930821 | 0.896655 |
| Eğitim süresi (sn) | 3.045 | 2.882 | 3.180 |
| Optimizer iterasyonu | 660 | 660 | 660 |
| TN (doğru normal) | 271 | 273 | 281 |
| FP (yanlış alarm) | 29 | 27 | 19 |
| FN (kaçırılan anomali) | 3 | 0 | 3 |
| TP (doğru anomali) | 147 | 150 | 147 |

Accuracy = (TP + TN) / 450; Precision = TP / (TP + FP); Recall = TP / (TP + FN); F1 = 2 × Precision × Recall / (Precision + Recall). Anomali (1) pozitif sınıftır. Test MSE ve MAE, 450 kaydın altı standartlaştırılmış sensörü üzerinden hesaplanan yeniden oluşturma hatalarıdır.

**Model seçimi:** Sorudaki seçim kuralına göre en düşük ortalama ortak doğrulama MSE değerine sahip **A - MSE (0.345086)** kaydedilmiştir. Test sonuçları görüldükten sonra seçim değiştirilmemiştir.

**Test yorumu:** Model C (Huber), testte en yüksek accuracy (%95.11) ve F1 (%93.04) değerini elde etti; 19 yanlış alarm ile üç model arasındaki en düşük yanlış alarm sayısına sahip. Model B (MAE) 150 anomalinin tamamını yakaladı (recall %100), ancak 27 yanlış alarm verdi. Model A (MSE), doğrulamada en iyi yeniden oluşturmayı gerçekleştirdi; testte 147 anomaliyi doğru yakaladı, 3 anomalinin tespitinde başarısız oldu ve 29 yanlış alarm verdi. Huber bu deneyde test sınıflandırma başarısı bakımından daha dengeli, MAE anomali kaçırmama bakımından daha güçlü, MSE ise doğrulama kriteri bakımından en başarılı modeldir. Bu sonuçlar bu sentetik veri setine ve başlangıca özgüdür.

![Eğitim ve doğrulama eğrileri](graphs/loss_curves.png)

![Confusion matrix](graphs/confusion_matrices.png)

![Üç modelin performans metrikleri](graphs/metric_comparison.png)

![Anomali skorları ve eşikler](graphs/error_distributions.png)

Her matriste satırlar gerçek sınıfı, sütunlar tahmini sınıfı gösterir. Daha ayrıntılı metrikler `results.csv`, her epoch kaybı `outputs/training_history.csv`, doğrulama skorları `outputs/validation_scores.csv` ve her test tahmini `outputs/test_predictions.csv` içindedir.

## 9. Sistem doğrulama testleri

`test_system.py` kaydedilmiş sistemi aşağıdaki sekiz senaryo üzerinde çalıştırır. Sekizinci senaryoda iki ayrı tahmin yapılır. Kontrol için her girişte altı sensör içeren aşağıdaki normal örnek kullanılmış ve ilgili alan değiştirilmiştir.

```json
{"Temperature": 50, "Vibration": 0.8, "Pressure": 3.5, "Motor_RPM": 1400, "Current": 10, "Working_Hours": 12}
```

| Senaryo | Beklenen | Gerçek | Ortak MSE | Sonuç |
|---|---|---|---:|---|
| 1. Normal çalışma | NORMAL | NORMAL | 0.081445 | Başarılı |
| 2. Aşırı sıcaklık | ANOMALİ | ANOMALİ | 8.666993 | Başarılı |
| 3. Yüksek titreşim | ANOMALİ | ANOMALİ | 8.708770 | Başarılı |
| 4. Negatif motor devri | HATA | HATA | — | Başarılı |
| 5. Eksik sensör | HATA | HATA | — | Başarılı |
| 6. Sayısal alanda metin | HATA | HATA | — | Başarılı |
| 7. Tüm sensörler sıfır | HATA | HATA | — | Başarılı |
| 8a. Aynı sensör, arşiv A | NORMAL | NORMAL | 0.081445 | Başarılı |
| 8b. Aynı sensör, arşiv B | NORMAL | NORMAL | 0.081445 | Başarılı |

- Aşırı sıcaklık: Temperature=120. Yüksek titreşim: Vibration=5.
- Negatif Motor_RPM, eksik Pressure, Current alanında metin ve tüm sıfır değer paketi kontrollü hata üretir. Ayrıca sonlu olmayan değerler ve 24'ten büyük Working_Hours da reddedilir.
- Modelin normal eğitim aralıkları geçerli girdi sınırları değildir: yüksek sıcaklık veya titreşim gibi olası arızalar model tarafından değerlendirilir.
- İki makinenin Machine_ID, Maintenance_Note ve Archived_Task değerleri farklı, altı sensör değeri aynıdır. Her ikisi **NORMAL** ve **0.081445** hata skoru vermiştir; sonuçlar tam eşleşir. Metaverinin tahmine etkisi yoktur.

Kontrol çıktıları: [outputs/system_tests.csv](outputs/system_tests.csv). **9/9 kontrol başarılı (8 senaryo).**

## 10. Model kaydetme ve yeniden yükleme

- `anomaly_model.keras`: doğrulama ortak MSE kriterine göre seçilen A modeli.
- `scaler.joblib`: yalnızca eğitim verisinden öğrenen StandardScaler.
- `config.json`: özellik sırası, model adı, eşik, seçim kriteri ve eğitim ayarları.
- `predict.py`: model/scaler/config yüklenir; yeniden eğitim çağrısı yapılmaz.

Model kaydedildikten sonra tüm 450 test kaydı için önceden hesaplanan yeniden oluşturma değerleri, MSE skorları ve etiketler diskten tekrar yüklenen modelle karşılaştırıldı.

| Doğrulama | Gerçek sonuç |
|---|---|
| Ölçekleyici çıktısı | Birebir eşleşti |
| Eşik | Birebir eşleşti |
| Yeniden oluşturma değerlerinin en büyük mutlak farkı | 0.0000000000 |
| MSE skorlarının en büyük mutlak farkı | 0.0000000000 |
| 450 test etiketinin tamamı | Birebir eşleşti |

Kanıt: [outputs/reload_verification.json](outputs/reload_verification.json).

## 11. Teknik değerlendirme soruları

**1. Bottleneck katmanının görevi nedir?**  
Normal sensör verisini altı boyuttan üç boyutlu gizli temsile sıkıştırır; kopyalama yerine temel özellikleri öğrenmeyi teşvik eder.

**2. MSE, MAE ve Huber Loss farkı nedir?**  
MSE büyük hatalara karesel ceza verir. MAE hata büyüklüğüne doğrusal ceza verir. Huber küçük hatalara karesel, büyük hatalara doğrusal ceza vererek ikisini birleştirir. Huber delta değeri 1,0'dır.

**3. Hangi kayıp daha başarılı oldu?**  
Ödevin seçim ölçütü olan doğrulama ortalama ortak MSE'ye göre A (0.345086) seçildi. Sadece testte F1 ve accuracy açısından C en iyi; recall açısından B en iyi. Bu iki değerlendirme birbirine karıştırılmamalıdır.

**4. Üç modelin toplam iterasyonu kaçtır?**  
Her epoch için ceil(1050 / 32) = 33 minibatch (32 tam minibatch + son 26 kayıt). 20 epoch × 33 = 660 Adam güncellemesi/model; 3 × 660 = **1980 güncelleme**. Doğrulama iterasyonları model ağırlıklarını güncellemez. Sonuç optimizer.iterations ile doğrulandı.

**5. Hangi sütunlar dışarıda kaldı?**  
Record_ID ve Machine_ID kimlik bilgileri oldukları için; Is_Anomaly hedef etiketi olduğu ve veri sızıntısına neden olabileceği için; Maintenance_Note ve Archived_Task sensör olmayan açıklama/metaveri oldukları için modelden çıkarıldı.

**6. Hangi arşiv gereksinimleri uygun değil?**  
A-102 duygu analizi, A-104 personel takip arayüzü, A-105 iki çıkışlı eski sınıflandırma yapılandırması, A-106 satış tahmini ve A-108 yemek menüsü. A-101, A-103 ve A-107 ise sensör arızası veya bakım bağlamıyla ilgili olup sadece açıklama olarak yer alır.

**7. Anomali eşiği yükselirse ne olur?**  
Hata skoru yüksek olsa bile daha fazla kayıt normal kabul edilir; yanlış alarm sayısı azalır (artmaz), fakat kaçırılan anomaliler artar. Eşik değişimi ilgili kayıtları etkilemezse bu sayılar aynı kalabilir. Eşik düşerse duyarlılık artabilir, yanlış alarmlar da artabilir. Eşik test verisine göre değiştirilmemelidir.

## Çalıştırma

Python 3.12.16 (Python 3.12 önerilir). Terminalde proje klasörünü açın:

```bash
python -m pip install -r requirements.txt
python predict.py
python test_system.py
```

Bu üç komut eğitilmiş modeli kullanır; yeniden eğitim gerekmez. Kendi JSON girdinizi örneğin `sample_input.json` biçiminde hazırlayıp şu komutu çalıştırabilirsiniz:

```bash
python predict.py --file sample_input.json
```

Sıfırdan veri üretmek ve üç modeli yeniden eğitmek için:

```bash
python train.py
```

Bu komut veri setini, modeli, `results.csv`, grafikleri ve doğrulama çıktılarını yeniden oluşturur. README'deki sayılar bu paketin belgelenen çalıştırmasına aittir; başka ortamda eğitilirse güncellenmelidir. Eğitim süreleri donanıma bağlıdır. `dataset.py` tek başına çalıştırılarak CSV de üretilebilir.

**Google Colab alternatifi:** ZIP paketini Colab'a yükleyip açın; notebook hücresinde proje klasörüne `%cd` ile girin ve `!python -m pip install -r requirements.txt`, ardından `!python train.py` ya da mevcut modeli kullanmak için `!python predict.py` çalıştırın. Colab'da varsayılan ortam/paket sürümleri değişebildiğinden sonuç ve uyumluluk farklılıkları olabilir; doğrulanmış ortam aşağıda belirtilmiştir.

## GitHub depo yapısı

```text
Endustriyel_Anomali_Tespit/
├── dataset.py
├── train.py
├── predict.py
├── test_system.py
├── factory_dataset.csv
├── anomaly_model.keras
├── scaler.joblib
├── config.json
├── sample_input.json
├── results.csv
├── requirements.txt
├── README.md
├── AI_LOG.md
├── .gitignore
├── graphs/
│   ├── loss_curves.png
│   ├── confusion_matrices.png
│   ├── error_distributions.png
│   └── metric_comparison.png
└── outputs/
    ├── model_summary.txt
    ├── parameter_calculation.csv
    ├── split_membership.csv
    ├── training_history.csv
    ├── validation_scores.csv
    ├── test_predictions.csv
    ├── system_tests.csv
    ├── reload_verification.json
    ├── run_info.json
    └── training_log.txt
```

## Deney ortamı ve sınırlamalar

Gerçek çalıştırma: Python 3.12.16, TensorFlow 2.20.0 (CPU), Keras 3.16.0, scikit-learn 1.8.0. Rastgelelik tohumu 42. Başlangıç ağırlıkları ve veri bölmeleri denetlenmiştir; kullanılan donanım ve kütüphane sürümüne göre eğitim süreleri ve küçük sayısal farklar değişebilir. Gerçek üretim verisi kullanılmadığından sonuçlar genellenemez; model yeni fabrika/makine koşullarında ayrıca doğrulanmalıdır. Kullanım gereği yalnızca bu güvenilir proje paketindeki model ve joblib dosyaları yüklenmelidir.

**Kaynak:** Bartın Üniversitesi / Bartın MYO, Uygulamalı Quiz: Endüstriyel Anomali Tespit Sistemi, öğretim elemanının sağladığı ödev yönergesi.
