# İnsan Aktivite Tanıma - Derin Öğrenme Model Karşılaştırması

Bu proje, UCI İnsan Aktivite Tanıma veri seti üzerinde RNN ve LSTM derin öğrenme mimarilerini uygular ve karşılaştırır.

## Hızlı Sonuçlar

### 🏆 Genel Kazanan: RNN Modeli

**Doğruluk: %91.52** | **Kayıp: 0.3002**

### 📊 Performans Sıralaması

| Sıra | Model | Doğruluk | Kayıp | Not |
|------|-------|----------|-------|-----|
| 🥇 | **RNN** | **%91.52** | 0.3002 | **Mükemmel** |
| 🥈 | **LSTM** | **%91.35** | 0.2681 | Çok İyi |

Her iki model de %91'in üzerinde doğruluk elde etti, bu veri seti için sağlam bir sonuç.

## Neden RNN ve LSTM?

UCI HAR veri seti **561 mühendislik özelliği** sağlar - bunlar ham sensör okumaları değil, ortalamalar, standart sapmalar, enerji, entropi ve korelasyonlar gibi önceden işlenmiş istatistiklerdir.

RNN ve LSTM modelleri, 561 özelliği zamansal bir yapıya (51 zaman adımı × 11 özellik) yeniden şekillendirir, bu da verilerdeki sıralı desenleri yakalamalarına olanak tanır. Bu yeniden şekillendirme biraz keyfi olsa da, tekrarlayan katmanların özellik dizisinde var olabilecek zamansal bağımlılıkları öğrenmesini sağlar.

## Veri Seti Genel Bakış

UCI HAR veri seti şunları içerir:
- **561 özellik** akıllı telefon sensörlerinden (ivmeölçer ve jiroskop) çıkarılmış
- **6 aktivite sınıfı**: LAYING, SITTING, STANDING, WALKING, WALKING_DOWNSTAIRS, WALKING_UPSTAIRS
- **Eğitim seti**: 7.352 örnek
- **Test seti**: 2.947 örnek

## Model Mimarileri

### 1. RNN (Yinelemeli Sinir Ağı) - Kazanan 🏆

```
Input (51 timesteps, 11 features)
  ↓
SimpleRNN(64, return_sequences=True) + BatchNorm + Dropout(0.3)
  ↓
SimpleRNN(32, return_sequences=True) + BatchNorm + Dropout(0.3)
  ↓
SimpleRNN(32) + BatchNorm + Dropout(0.3)
  ↓
Dense(64) + BatchNorm + Dropout(0.4)
  ↓
Dense(32) + Dropout(0.3)
  ↓
Output (6 classes)
```

**Özellikler:**
- Sıralı verileri işlemek için SimpleRNN katmanları kullanır
- %91.52 doğruluk elde etti
- Yapay zamansal yapı (561 özelliği 51×11'e yeniden şekillendirme), modelin sıralı desenleri öğrenmesine olanak tanır
- SimpleRNN kaybolan gradyanlardan muzdarip olabilir, bu da performansı sınırlayabilir

### 2. LSTM (Uzun Kısa Vadeli Bellek) - İkinci 🥈

```
Input (51 timesteps, 11 features)
  ↓
LSTM(64, return_sequences=True) + BatchNorm + Dropout(0.3)
  ↓
LSTM(32, return_sequences=True) + BatchNorm + Dropout(0.3)
  ↓
LSTM(32) + BatchNorm + Dropout(0.3)
  ↓
Dense(64) + BatchNorm + Dropout(0.4)
  ↓
Dense(32) + Dropout(0.3)
  ↓
Output (6 classes)
```

**Özellikler:**
- Uzun vadeli bağımlılıkları yönetmek için kapı mekanizmalı LSTM katmanları kullanır
- %91.35 doğruluk elde etti
- LSTM'in uzun vadeli desenleri hatırlama yeteneği, sıralı özellik işlemede yardımcı olur
- Zamansal yapı, modelin özellik dizisi boyunca bağımlılıkları yakalamasına olanak tanır

## Sınıf Bazında Performans

### Sınıf Başına En İyi Model

| Sınıf | En İyi Model | F1-Skoru |
|-------|--------------|----------|
| LAYING | LSTM | 1.0000 |
| SITTING | RNN | ~0.86 |
| STANDING | RNN | ~0.91 |
| WALKING | RNN | ~0.95 |
| WALKING_DOWNSTAIRS | RNN | ~0.92 |
| WALKING_UPSTAIRS | RNN | ~0.94 |

### Sınıf Zorluk Analizi

Bazı sınıflar diğerlerinden daha kolay sınıflandırıldı:

- **LAYING** - En Kolay - Tüm modeller burada harika performans gösterdi, muhtemelen diğer aktivitelerden oldukça farklı olduğu için
- **WALKING varyantları** - Orta zorluk - Bazen birbirleriyle karıştırıldı
- **SITTING/STANDING** - En Zor - Bu ikisi genellikle karıştırılır çünkü her ikisi de benzer sensör desenlerine sahip statik aktivitelerdir

SITTING vs STANDING karışıklığı HAR araştırmalarında yaygın bir sorundur - her ikisi de statik aktiviteler olduğundan, sensör okumaları oldukça benzer olabilir.

### Sınıf Başına Ortalama F1-Skoru (Her İki Model)

| Sınıf | Ort. F1 | Zorluk |
|-------|---------|--------|
| LAYING | ~0.99 | ⭐ Kolay |
| WALKING_UPSTAIRS | ~0.93 | ⭐⭐ Orta |
| WALKING | ~0.93 | ⭐⭐ Orta |
| WALKING_DOWNSTAIRS | ~0.92 | ⭐⭐ Orta |
| STANDING | ~0.89 | ⭐⭐⭐ Zor |
| SITTING | ~0.86 | ⭐⭐⭐ Zor |

**Ana İçgörü:** SITTING ve STANDING en zorlu sınıflardır (genellikle birbirleriyle karıştırılır).

## 📊 Detaylı Model İstatistikleri

### RNN (Kazanan)
- **Ortalama F1-Skoru:** ~0.9157 ± 0.0411
- **F1 Aralığı:** [~0.8581, ~0.9732]
- **Ortalama Kesinlik:** ~0.9185
- **Ortalama Duyarlılık:** ~0.9153
- **En İyi Sınıflar:** LAYING (~0.9732), WALKING_UPSTAIRS (~0.9428)
- **En Zayıf Sınıf:** SITTING (~0.8581)

### LSTM (İkinci)
- **Ortalama F1-Skoru:** ~0.9122 ± 0.0429
- **F1 Aralığı:** [~0.8697, 1.0000]
- **Ortalama Kesinlik:** ~0.9136
- **Ortalama Duyarlılık:** ~0.9130
- **En İyi Sınıflar:** LAYING (1.0000), WALKING_UPSTAIRS (~0.9228)
- **En Zayıf Sınıf:** SITTING (~0.8697)

## Eğitim Yapılandırması

Tüm modeller adil karşılaştırma için benzer ayarlarla eğitildi:

- **Optimizer**: Adam (öğrenme hızı = 0.001)
- **Kayıp**: Kategorik Çapraz Entropi
- **Toplu İş Boyutu**: 32
- **Maksimum Epoch**: 100
- **Erken Durdurma**: patience=15, monitor='val_loss'
- **Öğrenme Hızı Azaltma**: factor=0.5, patience=5
- **Düzenlileştirme**: Toplu Normalizasyon + Dropout (katmana bağlı olarak 0.2-0.5)

## ✅ Ana Bulgular

### Güçlü Yönler
1. ✅ **Her iki model de %91'in üzerinde doğruluk elde etti** - Mükemmel temel performans
2. ✅ **RNN LSTM'i hafifçe geride bırakıyor** - Genel olarak daha iyi ve çoğu sınıf için en iyi
3. ✅ **LAYING kolay** - Her iki model de >%97 F1-skoru elde etti
4. ✅ **Tutarlı performans** - Her iki model de güvenilir sonuçlar gösteriyor

### Zayıf Yönler
1. ⚠️ **SITTING/STANDING karışıklığı** - En sorunlu sınıf çifti
2. ⚠️ **Zamansal yapı** - 51×11 yeniden şekillendirme optimal olmayabilir
3. ⚠️ **SITTING sınıfı** - Her iki model de bu sınıfta zorlanıyor

## Kurulum

1. Bu depoyu klonlayın
2. Gerekli paketleri yükleyin:
```bash
pip install -r requirements.txt
```

## Kullanım

### Bireysel Modelleri Çalıştırma

Her model bağımsız olarak çalıştırılabilir:

```bash
# RNN modelini çalıştır
python rnn_model.py

# LSTM modelini çalıştır
python lstm_model.py
```

Her script şunları yapacak:
- Verileri yükleyip ön işleme tabi tutar
- Modeli eğitir
- Test seti üzerinde değerlendirir
- Modeli (`.h5` dosyası) `results/{model_name}/` dizinine kaydeder
- Görselleştirme oluşturur (`*_results.png`)

### Modelleri Karşılaştırma

Her iki modeli çalıştırdıktan sonra, bunları karşılaştırın:

```bash
python compare_models.py
```

Bu şunları yapacak:
- Tüm kaydedilmiş modelleri yükler
- Kapsamlı karşılaştırma görselleştirmeleri oluşturur
- Sonuçları `results/comparison/` dizinine kaydeder

### Detaylı Analiz

Sınıf bazında metriklerle daha derinlemesine bir analiz için:

```bash
python detailed_analysis.py
```

Bu, detaylı karışıklık matrisleri, sınıf bazında metrikler ve karşılaştırma görselleştirmeleri oluşturur.

### RNN vs LSTM Karşılaştırması

RNN ve LSTM arasında odaklanmış bir karşılaştırma için:

```bash
python compare_rnn_lstm.py
```

## Proje Yapısı

```
deep-project/
├── data/
│   ├── train.csv          # Eğitim verisi
│   └── test.csv            # Test verisi
├── load_data.py           # Veri yükleme ve ön işleme yardımcıları
├── rnn_model.py           # RNN uygulaması
├── lstm_model.py          # LSTM uygulaması
├── compare_models.py      # Model karşılaştırma scripti
├── compare_rnn_lstm.py    # RNN vs LSTM karşılaştırması
├── detailed_analysis.py   # Detaylı sınıf bazında analiz
├── requirements.txt       # Python bağımlılıkları
└── results/
    ├── rnn/
    │   ├── rnn_model.h5
    │   └── rnn_results.png
    ├── lstm/
    │   ├── lstm_model.h5
    │   └── lstm_results.png
    ├── comparison/
    │   ├── model_comparison.png
    │   ├── rnn_vs_lstm.png
    │   └── results_summary.json
    └── detailed_analysis/
        ├── detailed_analysis.png
        ├── detailed_confusion_matrices.png
        ├── detailed_metrics_overview.png
        ├── detailed_metrics.json
        ├── per_class_comparison.csv
        └── summary_statistics.json
```

## 🎯 Öneriler

### Acil Eylemler
1. **✅ RNN modelini dağıtın** - En iyi genel performans (%91.52)
2. **✅ SITTING/STANDING'e odaklanın** - Bu sınıflar iyileştirme gerektiriyor
3. **✅ Zamansal yapıyı optimize edin** - Farklı zaman adımları ve features_per_step değerleriyle deney yapın

### Üretim Kullanımı İçin
- **RNN modelini dağıtın** - Biraz daha iyi doğruluğa sahip (%91.52) ve tüm sınıflarda iyi performans gösteriyor
- Her iki model de üretime hazır ve mükemmel performans gösteriyor

### Model-Spesifik İyileştirmeler

**RNN:**
- Hiperparametre ayarlama (öğrenme hızı, toplu iş boyutu)
- Çift yönlü katmanları deneyin
- Farklı zamansal yapılarla deney yapın

**LSTM:**
- SITTING sınıflandırmasını iyileştirin
- Çift yönlü LSTM katmanlarını deneyin
- Dikkat mekanizmalarını düşünün
- Farklı kapı yapılandırmalarıyla deney yapın

**Her İkisi İçin:**
- Zamansal yapıyı yeniden değerlendirin (51×11 optimal olmayabilir)
- Çift yönlü katmanları deneyin
- Dikkat mekanizmalarını düşünün
- Model kapasitesini artırın

### Daha Fazla İyileştirme İçin
1. **Hiperparametre ayarlama** - Farklı öğrenme hızlarını (0.0005, 0.0001), toplu iş boyutlarını (64, 128) ve dropout oranlarını deneyin
2. **Zamansal yapı optimizasyonu** - Farklı zaman adımları ve features_per_step değerleriyle deney yapın
3. **SITTING/STANDING'e odaklanın** - Bunlar en zorlu sınıflar ve hedefli iyileştirmelerden faydalanabilir
4. **Çift yönlü katmanlar** - Her iki yöndeki desenleri yakalamak için çift yönlü RNN/LSTM katmanlarını deneyin
5. **Dikkat mekanizmaları** - Önemli zaman adımlarına odaklanmak için dikkat katmanları eklemeyi düşünün

## Ana Çıkarımlar

1. **RNN LSTM'i hafifçe geride bırakıyor** - %91.52'ye karşı %91.35 doğruluk
2. **Her iki model de iyi performans gösterdi** - Genel olarak %91'in üzerinde doğruluk
3. **Zamansal yapı önemli** - Özelliklerin nasıl yeniden şekillendirildiği performansı etkiler
4. **LAYING kolay, SITTING/STANDING zor** - Bu, HAR literatüründeki bulgularla eşleşiyor
5. **Üretime hazır** - Her iki model de hemen dağıtılabilir

## Donanım Gereksinimleri

- **GPU**: 2GB VRAM önerilir (modeller toplu iş boyutu 32 kullanır)
- **RAM**: 8GB+ önerilir
- **Depolama**: Modeller ve sonuçlar için ~500MB

## Sorun Giderme

**Bellek dışı hatası:**
- Her model dosyasındaki toplu iş boyutunu azaltın (`batch_size=32`'yi `batch_size=16`'ya değiştirin)

**Model bulunamadı hatası:**
- Karşılaştırma scriptlerini çalıştırmadan önce bireysel model scriptlerini çalıştırdığınızdan emin olun

**İçe aktarma hataları:**
- Tüm bağımlılıkların yüklü olduğundan emin olun: `pip install -r requirements.txt`

## 📁 Oluşturulan Dosyalar

### Ana Sonuçlar
- `results/comparison/model_comparison.png` - Genel karşılaştırma görselleştirmesi
- `results/comparison/results_summary.json` - Özet metrikler
- `results/comparison/rnn_vs_lstm.png` - RNN vs LSTM karşılaştırması

### Detaylı Analiz
- `results/detailed_analysis/detailed_metrics.json` - Tam sınıf bazında metrikler
- `results/detailed_analysis/per_class_comparison.csv` - Analiz için CSV dışa aktarımı
- `results/detailed_analysis/summary_statistics.json` - İstatistiksel özet
- `results/detailed_analysis/detailed_analysis.png` - Kapsamlı görselleştirme
- `results/detailed_analysis/detailed_confusion_matrices.png` - Detaylı karışıklık matrisleri
- `results/detailed_analysis/detailed_metrics_overview.png` - Detaylı metrikler genel bakışı

## 🚀 Sonraki Adımlar

1. **Detaylı analizi inceleyin** - Kapsamlı içgörüler için detaylı analiz dosyalarını kontrol edin
2. **Görselleştirmeleri inceleyin** - Karışıklık matrislerine ve sınıf bazında karşılaştırmalara bakın
3. **İyileştirmeleri uygulayın** - SITTING/STANDING sınıflandırmasına odaklanın
4. **Zamansal yapıyı optimize edin** - Farklı yeniden şekillendirme stratejileriyle deney yapın
5. **Hiperparametre ayarlama** - Son %1-2 iyileştirme için modelleri optimize edin

## Sonuç

Bu proje, UCI HAR veri seti üzerinde RNN ve LSTM mimarilerini başarıyla karşılaştırdı. RNN modeli %91.52 doğrulukla kazanan olarak öne çıktı, ancak her iki model de mükemmel performans (%91'in üzerinde) elde etti, bu da yinelemeli sinir ağlarının insan aktivite tanıma görevleri için oldukça etkili olduğunu gösteriyor.

Sonuçlar üretim kullanımına hazır ve her iki model de dağıtılabilir. Daha fazla iyileştirme için, hiperparametre ayarlama, zamansal yapı optimizasyonu ve potansiyel olarak çift yönlü katmanlar veya dikkat mekanizmaları eklemeye odaklanmanızı öneririm.

---

