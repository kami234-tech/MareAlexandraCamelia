## 1. Întrebarea

Întrebarea 3: Ce features dau cea mai bună clasificare a genului? (Măsura: acuratețe macro; Datele: `book-descriptions.csv`)

## 2. Rezultatele

Copiați aici cifrele afișate de program.

| Configurația | Rezultate |
| - | - |
| C1 (FeaturizeText implicit – referință) | MacroAccuracy: 74,50%, MicroAccuracy: 74,72%, LogLoss: 0,8285, Timp antrenare: 18042 ms |
| C2 (Doar cuvinte 1–2 grame, TF-IDF, fără char n-grams) | MacroAccuracy: 77,55%, MicroAccuracy: 77,74%, LogLoss: 0,7659, Timp antrenare: 2013 ms |
| C3 (Cuvinte 1–2 grame + caractere 4-grame, TF-IDF) | MacroAccuracy: 75,37%, MicroAccuracy: 75,47%, LogLoss: 0,7973 |

## 3. Concluzia și implementarea

- Configurația aleasă: C2 (Doar cuvinte 1–2 grame, TF-IDF, fără char n-grams) · de ce: obține cea mai mare acuratețe macro (**77,55%**, cu +3,05 puncte procentuale peste referința C1) și cel mai mic LogLoss (**0,7659**), reducând totodată timpul de antrenare de la 18042 ms la 2013 ms.
- Unde este implementată în aplicație: modelul câștigător este salvat în `Biblioteca/MLModels/GenreClassifier.zip`, endpoint-ul `SuggestGenre` din `Biblioteca/Controllers/BooksController.cs` întoarce primele 3 genuri ordonate după scor, iar butonul „Sugerează genul” din `Biblioteca/Views/Books/Create.cshtml` afișează cele 3 genuri cu procentele lor.

## 4. Folosirea AI

- Instrumente folosite: asistent AI (Gemini)
- La ce pași: sugestii de configurare pentru opțiunile `FeaturizeText` și ajutor la redactarea textului din raport; rularea experimentelor, verificarea rezultatelor.