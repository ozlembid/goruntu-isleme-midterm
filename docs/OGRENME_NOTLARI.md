# Öğrenme notları: her adım neden böyle?

Bu notlar kodun yaptığı her şeyin arkasındaki mantığı açıklar. Raporu kendi cümlelerinle yazarken
ve sunumda/sözlüde sorulara cevap verirken buradan yararlanabilirsin.

---

## 1. Problem: neden "sayım" zor?

Floresan görüntüde hücre çekirdekleri arka plandan parlaktır, bu yüzden "eşikle ve say" fikri
ilk bakışta yeterli görünür. Ama dört şey işleri zorlaştırır:

1. **Parlaklık çeşitliliği:** Bazı hücreler çok sönüktür. Tek bir global eşik parlak hücreleri yakalarken
   sönükleri kaçırır (eksik sayım, Bias < 0).
2. **Temas eden hücreler:** İki hücre birbirine değiyorsa ikili maskede tek bir bağlı bölge olurlar ve
   bir hücre gibi sayılırlar. Ödev bunu özellikle vurguluyor: *referans sayı ≠ bağlı bölge sayısı*.
3. **Gürültü:** Arka plandaki tek tük parlak pikseller küçük "sahte nesneler" üretir (fazla sayım, Bias > 0).
4. **Hücre içi doku:** Çekirdeğin içi homojen değildir. Eşikleme bir hücreyi birden fazla parçaya bölebilir.

Pipeline'daki her adım bu sorunlardan birini çözmeye çalışır. Raporda her adımı **hangi sorunu çözdüğüyle**
ilişkilendirirsen tartışma bölümün güçlü olur.

---

## 2. Veri bölünmesi: neden üç küme?

| Küme | Ne için | Ne yapılamaz |
|---|---|---|
| Geliştirme (10) | Parametre ve yöntem denemek | — |
| Doğrulama (5) | Adaylar arasında seçim yapmak | Parametre ayarlamak |
| Test (15) | Seçilen yöntemin **genelleme** başarısını ölçmek | Hiçbir karar vermek |

Test referanslarına bakıp yöntemi değiştirirsen test hatası artık "görülmemiş veri" hatası olmaz,
iyimser bir tahmine dönüşür. Buna **veri sızıntısı** denir. Kilit commit'i bunu kanıtlamak için var.

Test neden **farklı sekanstan** (02) alınıyor? Aynı sekansın kareleri birbirine çok benzer
(aynı hücreler birkaç dakika sonra). Farklı sekans gerçekten bağımsız bir sınav olur.

**Seed:** `numpy.random.default_rng(31043)` aynı seed ile her çalıştırmada aynı sayı dizisini üretir.
Bu yüzden seçim tekrarlanabilir.

**Boşluk kuralı (≥ 5 kare):** Ardışık kareler neredeyse aynıdır. Geliştirme karesi 40 ve doğrulama karesi 41
olsaydı doğrulama aslında geliştirmenin kopyası olurdu.

---

## 3. Referans sayı (TRA)

`man_trackXXX.tif` dosyasında her hücre kendine özgü bir tamsayı ile işaretlidir (0 = arka plan).
`np.unique(etiketler)` içinde sıfır dışındaki değerlerin sayısı o karedeki hücre sayısıdır.
TRA işaretçileri **tam hücre maskesi değildir**, hücrenin içinde küçük bir bölgedir.
Bu yüzden piksel düzeyinde değil, sayım düzeyinde değerlendirme yapıyoruz.

---

## 4. Baseline: Otsu + bağlı bileşen

**Otsu:** Histogramı iki sınıfa (arka plan / ön plan) ayıran eşiği arar. Seçtiği eşik
**sınıflar arası varyansı en büyük** yapandır. Histogram iki tepeliyse iyi çalışır.
Floresan görüntüde arka plan çok baskın olduğu için histogram genelde tek büyük tepe ve uzun
bir kuyruktan oluşur. Otsu bu durumda eşiği yüksek seçip sönük hücreleri kaçırabilir.

**Bağlı bileşen etiketleme (CCL):** Birbirine değen ön plan piksellerini aynı nesne olarak etiketler.
8-komşuluk kullanılırsa çapraz komşular da bağlı sayılır.

**Min. alan eşiği:** Bundan küçük nesneler gürültü kabul edilip atılır. Deneylerde min_area=0 ile
sayımın patladığını göreceksin (yüzlerce tek piksellik nesne çıkar). Bu, eşiğin neden gerekli olduğunun
sayısal kanıtıdır.

---

## 5. Yoğunluk dönüşümleri

| Yöntem | Ne yapar | Ne zaman işe yarar | Risk |
|---|---|---|---|
| Orijinal | hiçbir şey | karşılaştırma noktası | — |
| Contrast stretching | [p1, p99.5] aralığını 0-255'e doğrusal yayar | görüntü dar bir aralığa sıkışmışsa | Doğrusal olduğu için Otsu sonucunu çoğu zaman pek değiştirmez |
| Histogram eşitleme | CDF ile histogramı düzleştirir | düşük kontrast | Arka plan baskın olduğu için **arka plan gürültüsünü büyütür**, fazla sayıma yol açabilir |
| CLAHE | küçük bölgelerde, kırpma sınırlı eşitleme | düzensiz aydınlatma, sönük hücreler | clip büyüdükçe gürültü artar |
| Histogram eşleme | histogramı bir referans görüntününkine benzetir | kareler arası parlaklık farkı | referans yalnızca geliştirme kümesinden seçilir |

**Önemli gözlem:** Otsu gibi histogram tabanlı eşikler, **monoton** bir dönüşümden sonra aynı pikselleri
ayırma eğilimindedir. Contrast stretching monotondur, bu yüzden etkisi küçük olabilir. Bu bir "başarısızlık" değildir,
raporda açıklanması gereken bir bulgudur.

---

## 6. Filtreler

- **Gaussian:** Her pikseli komşularının ağırlıklı ortalamasıyla değiştirir. Kernel büyüdükçe gürültü azalır ama
  kenarlar bulanıklaşır. İki yakın hücre arasındaki koyu boşluk dolabilir, hücreler birleşebilir.
- **Median:** Komşuluğun medyanını alır. Tek tük aykırı pikselleri siler, kenarları Gaussian'dan iyi korur.
- **Bilateral:** Hem uzaklığa hem yoğunluk farkına göre ağırlık verir, kenarları koruyarak yumuşatır. Daha yavaştır.
- **Laplacian keskinleştirme:** `[[0,-1,0],[-1,5,-1],[0,-1,0]]` çekirdeğiyle konvolüsyon yapar, kenarları vurgular ama
  **gürültüyü de büyütür**. Ham görüntüye uygulanınca genelde fazla sayıma yol açar.
- **Unsharp masking:** `f + a·(f − gauss(f))`. Önce yumuşatıp sonra keskinleştirmek gürültüyü kontrol altında tutar.

Raporda sorulacak soru: *kernel boyutu arttıkça MAE nasıl değişti?* Bunu deney tablosundan E-numaralarıyla göster.

---

## 7. Segmentasyon

- **Sabit eşik:** Basit ve hızlı, ama kareler arasında parlaklık değişirse kırılgandır.
  T değerini geliştirme görüntülerinin Otsu eşiklerinin ortalamasından türettik, yani keyfi seçmedik.
- **Otsu / Triangle / Li:** Her görüntü için eşiği otomatik bulan global yöntemlerdir. Triangle, tek büyük tepeli
  histogramlar (floresan görüntüler gibi) için tasarlanmıştır.
- **Adaptif eşik:** Her piksel için eşik, çevresindeki `block×block` bölgenin ortalaması − C'dir.
  Düzensiz arka planda işe yarar. **Dikkat:** Düz arka planda gürültü yerel ortalamanın üstüne çıkar ve
  arka plan "ön plan" sanılır. Bu yüzden C'yi daha negatif seçtik ve bir hibrit (adaptif ∧ 0.5·Otsu) ekledik.
- **K-means:** Pikselleri yoğunluğa göre k kümeye ayırır. En koyu küme arka plandır.

**Neden F1 geçerlilik koşulu?** Sayım hatası tek başına aldatıcı olabilir. Gürültülü bir maske 30 sahte nesne
üretip 30 gerçek hücreyi kaçırırsa sayım hatası 0 çıkar! TRA işaretçileriyle nesne eşleştirmesi (F1)
"doğru sayıyı doğru nesnelerle mi bulduk?" sorusunu cevaplar.

---

## 8. Morfoloji

| İşlem | Tanım | Etkisi |
|---|---|---|
| Erosion | SE tamamen nesnenin içine sığıyorsa piksel kalır | nesneler küçülür, ince köprüler kopar, küçük gürültü kaybolur. Sönük/küçük hücreler de kaybolabilir |
| Dilation | SE nesneye değiyorsa piksel ön plan olur | nesneler büyür, delikler dolar, **yakın hücreler birleşir** |
| Opening | erosion → dilation | gürültü ve ince bağlantılar gider, büyük nesnelerin boyutu korunur |
| Closing | dilation → erosion | küçük delikler ve çatlaklar kapanır, nesne parçaları birleşir |

**Sıra önemlidir:** `open > close` önce gürültüyü siler, sonra hücre içindeki delikleri kapatır.
`close > open` ise önce gürültü piksellerini birbirine bağlayıp büyütebilir, sonra opening bunları silemez.
Deney tablosunda iki sıranın farklı MAE vermesi bunun kanıtıdır.

**SE boyutu:** Küçük SE (3) yalnızca tek piksellik gürültüyü temizler. Büyük SE (11) iki hücre arasındaki ince
köprüyü koparabilir ama küçük hücreleri de silebilir.

---

## 9. Distance transform + watershed

1. Maskenin içindeki her piksel için en yakın arka plan pikseline uzaklık hesaplanır.
2. Yuvarlak bir hücrenin merkezinde uzaklık en büyüktür. Temas eden iki hücre **iki tepe** oluşturur.
3. Tepeler (yerel maksimumlar) işaretçi olur. `min_distance` iki tepe arasındaki en küçük mesafedir.
   Küçük değer aşırı bölütlemeye (bir hücre iki parça, Bias > 0), büyük değer yetersiz ayırmaya (Bias < 0) yol açar.
4. Watershed `-uzaklık` yüzeyini her işaretçiden "su basarak" doldurur. Havzaların buluştuğu yer sınır olur.

Deneylerde min_distance = 7, 11, 15, 21 denendi. MAE'nin bu parametreye göre U şeklinde değişmesi beklenir.

---

## 10. Metrikler

- `e = tahmin − gerçek`
- **MAE** = ort. |e|: "ortalama kaç hücre yanılıyoruz". Ana seçim metriği.
- **RMSE** = √ort. e²: büyük hataları daha çok cezalandırır. RMSE ≫ MAE ise birkaç karede büyük hata var demektir.
- **Bias** = ort. e: sistematik yön. + fazla sayım (aşırı bölütleme, gürültü), − eksik sayım (birleşme, kaçırılan sönük hücre).
- **Exact-count accuracy:** tam doğru sayılan kare oranı. Ödev bunun düşük olmasını normal kabul ediyor.

---

## 11. Hatalı sayımı analiz etmek (rapor için kontrol listesi)

Şekil 6'daki her hatalı örnek için şunlara bak:
- Kırmızı sınırın içinde iki camgöbeği + var mı? → **birleşme** (eksik sayım)
- Bir hücrede iki kırmızı bölge var mı? → **aşırı bölütleme** (fazla sayım)
- İçinde + olmayan kırmızı bölge var mı? → **sahte nesne / gürültü**
- Kırmızı bölge içermeyen + var mı? → **kaçırılan (sönük) hücre**
- Görüntü kenarında yarım hücre var mı? → kenar etkisi (referans sayar, biz küçük diye atmış olabiliriz)
- Mitoz geçiren hücre (çok parlak, küçük, bazen iki parça) var mı?

Zamansal grafikte (Şekil 5) gerçek sayı sabitken tahmin zıplıyorsa, iki hücre bir karede birleşmiş,
diğerinde ayrılmış olabilir. Bu, segmentasyonun eşiğe ne kadar hassas olduğunu gösterir.
