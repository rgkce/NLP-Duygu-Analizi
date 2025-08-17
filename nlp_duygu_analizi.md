# 📌 NLP’ye Giriş: IMDb Film Yorumları ile Basit Duygu Analizi

Doğal Dil İşleme (NLP), bilgisayarların insan dilini anlamasını ve işlemesini sağlayan bir yapay zeka alanıdır. Bu yazıda, IMDb film yorumlarını kullanarak basit bir **duygu analizi (sentiment analysis)** uygulaması geliştireceğiz. Amacımız, bir yorumun **pozitif** mi yoksa **negatif** mi olduğunu otomatik olarak sınıflandırmak.

---

## 🔹 NLP Nedir?

NLP (Natural Language Processing), metin veya konuşma verilerinden anlam çıkarmak için kullanılan teknikleri kapsar. Duygu analizi, NLP’nin en yaygın uygulamalarından biridir.

Örneğin:

- "Bu film harikaydı!" → **Pozitif**
- "Tam bir zaman kaybıydı." → **Negatif**

---

## 🔹 Veri Seti: IMDb Yorumları

`nltk` kütüphanesi içinde gelen **2000 film yorumu** ile çalışacağız. Her yorum, "pos" (pozitif) veya "neg" (negatif) etiketi taşır.

```python
from nltk.corpus import movie_reviews
import random

documents = [(list(movie_reviews.words(fileid)), category)
             for category in movie_reviews.categories()
             for fileid in movie_reviews.fileids(category)]

random.shuffle(documents)
print("Toplam yorum sayısı:", len(documents))
```

---

## 🔹 Veri Temizleme

Yorumları temizlerken:

- Tüm kelimeleri **küçük harfe** çevirdik.
- **Stopwords** (gereksiz bağlaçlar, zamirler) kaldırıldı.
- Noktalama işaretleri çıkarıldı.

Örnek çıktı:

```
['say', 'tell', 'seen', 'crisis', 'board', 'commercial', 'airliner']
Etiket: neg
```

---

## 🔹 TF-IDF ile Sayısallaştırma

Metinleri makine öğrenmesine uygun hale getirmek için **TF-IDF** yöntemini kullandık. Bu yöntem, kelimelerin önemini hesaplar.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform([" ".join(words) for words, label in documents])
```

Çıktı:

```
TF-IDF matris boyutu: (2000, 5000)
```

---

## 🔹 Model Eğitimi (Logistic Regression)

Veriyi eğitim ve test setine böldük, ardından Logistic Regression ile modelimizi eğittik.

```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

X_train, X_test, y_train, y_test = train_test_split(X, [label for _, label in documents], test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
```

✅ Sonuç:

```
Accuracy: 0.89
```

Modelimiz IMDb yorumlarını **%89 başarıyla** sınıflandırdı 🎉

---

## 🔹 Örnek Tahminler

Modeli birkaç yeni yorumda test ettik:

```python
examples = [
    "This movie was fantastic! I really loved the story and the characters.",
    "Terrible movie. Waste of time. The acting was awful.",
    "It was okay, not the best but not the worst either."
]

predictions = model.predict(vectorizer.transform(examples))
```

Çıktı:

```
Yorum: This movie was fantastic! ...
→ Tahmin: pos

Yorum: Terrible movie. Waste of time...
→ Tahmin: neg

Yorum: It was okay, not the best...
→ Tahmin: neg
```

---

## 🔹 Sonuç

- NLP ile basit bir duygu analizi uygulaması geliştirdik.
- Logistic Regression modeli, IMDb yorumlarında **%89 doğruluk** elde etti.
- Pozitif ve negatif yorumları büyük oranda doğru tahmin edebildi.

📌 **Çıkarım:** Bu temel yaklaşım, müşteri yorumları, sosyal medya gönderileri ve daha birçok metin analizi uygulamasına kolayca uyarlanabilir.
