# Yapay zekâ kullanım ve doğrulama günlüğü

## Kullanım kapsamı

Ödev yönergesinde yapay zekâ kullanımı serbesttir. Bu teslim taslağı Ceyda Çay'ın isteğiyle ChatGPT tarafından üretilmiştir. Kodların oluşturulması, deneylerin çalıştırılması, sonuçların yorumlanması ve README yazımı yapay zekâ desteğiyle gerçekleştirilmiştir. Bu günlük yapay zekâ tarafından hazırlanan ilk çalışma sürümünün gerçek işlemlerini kaydeder. Öğrencinin kişisel olarak yaptığı bir değişiklik veya öğrenci tarafından gözlemlenmiş bir hata henüz bildirilmediğinden bunlar yapılmış gibi yazılmamıştır. Öğrenci kendi kontrolünü gerçekleştirirse bu dosyaya gerçek düzenlemelerini ve gözlemlerini ekleyebilir.

| Bölüm | Yapay zekâ katkısı / uygulanan düzenleme |
|---|---|
| Veri üretimi | Sabit tohum, 1500 normal + 150 anomali, üç arıza senaryosu, sekiz arşiv kaydı, benzersiz Record_ID ve UTF-8 CSV. |
| Veri ön işleme | Altı sensör için açık özellik listesi; normal kayıtları 1050/150/300 olarak bölme; eğitim kayıtlarıyla StandardScaler fit; ayrık kayıt kimliği kontrolü. |
| Mimari | 6–64–32–16–3–16–32–64–6 Autoencoder; gizli katman ReLU, lineer bottleneck ve çıkış. Parametre hesaplamasının Keras özetiyle eşleşmesi için assert. |
| Adil deney | Üç bağımsız model ve Adam optimizer; başlangıç ağırlıklarının kopyalanması ve SHA-256 kontrolü; 20 epoch, batch 32, LR 0.001; Huber delta 1.0. |
| Eşik ve model seçimi | Ortak satır MSE; 95. yüzdelik doğrulama eşiği; minimum ortalama doğrulama MSE ile testten önce seçim. |
| Tahmin | Model, scaler ve eşik yükleme; eksik, metin, negatif, tüm sıfır, sonlu olmayan girdi kontrolleri. Metaveri özellik listesinin dışında. |
| Belgeler | Gerçek çalışma çıktılarından karşılaştırma tablosu, grafikler, teknik değerlendirme ve çalıştırma yönergeleri. |

## Karşılaşılan sorunlar ve alınan önlemler

- Başlangıç çalışma ortamında TensorFlow/Keras kurulu değildi; TensorFlow CPU 2.20.0 ve bağımlılıkları başarıyla kuruldu, üç model gerçekten çalıştırıldı.
- Ödevdeki eski arşiv yapılandırması (ör. iki nöron/Softmax/100 epoch) güncel Autoencoder göreviyle çeliştiği için bu kayıtlar açıklama alanı olarak saklandı; hiçbir eski proje talebi uygulanmadı.
- Farklı kayıp fonksiyonlarının ham değerleri doğrudan karşılaştırılabilir değildir. Tüm modeller için bağımsız ortak MSE skoru hesaplandı; model seçimi bu skorun normal doğrulamadaki ortalamasına göre yapıldı.
- Doğrulama ve test sızıntısını önlemek için ölçekleyici yalnızca eğitim bölümüyle fit edildi ve test bölümü seçim/eşik hesaplamasından sonra dönüştürüldü.
- Kayıp eğrilerindeki seviye farklılıklarının yanlış yorumlanmasını önlemek için her modelin kendi eğitim/doğrulama kayıpları ayrı grafik panellerinde gösterildi.

## Uygulanan doğrulamalar

- CSV satır sayısı, sınıf sayısı, normal değer aralıkları ve sekiz arşiv kimliği assert ile doğrulandı.
- Eğitim, doğrulama, test Record_ID kümelerinin kesişmediği ve eğitim/doğrulamada anomali olmadığı doğrulandı.
- Ölçekleyicinin yalnızca 1050 eğitim kaydına ait ortalama ve varyansı kullandığı kontrol edildi.
- Matematiksel parametre toplamı (6217) gerçek model.count_params() ve model.summary() ile karşılaştırıldı.
- Başlangıç ağırlıkları tam eşitlik ve SHA-256 ile kontrol edildi. Her optimizer 660, toplam 1980 güncelleme yaptı.
- Doğrulama eşikleri ayrı ayrı hesaplandı; her model için confusion matrix ve test metrikleri gerçek tahminlerden üretildi.
- Model A (MSE), yalnızca ortak doğrulama MSE ölçütüyle seçildi. Kaydetme ve yeniden yükleme sonrası 450 test etiketinin tamamı aynı, yeniden oluşturma farkı sıfır olarak ölçüldü.
- Sekiz sistem senaryosunda 9/9 kontrol başarılı. Özellikle farklı bakım/arşiv metnine rağmen aynı sensörleri içeren iki makinenin tahmin skoru tam eşleşti.

Kanıt dosyaları: `outputs/training_log.txt`, `outputs/model_summary.txt`, `outputs/split_membership.csv`, `outputs/validation_scores.csv`, `outputs/test_predictions.csv`, `outputs/system_tests.csv`, `outputs/reload_verification.json`, `outputs/run_info.json` ve `results.csv`.

## Öğrenci tarafından gözden geçirme

Teslimden önce öğrenci kodları çalıştırmalı, README'deki teknik açıklamaları incelemeli ve eğer yaptığı ek düzenleme/karşılaştığı sorun varsa gerçek gözlemleri bu günlüğe eklemelidir.
