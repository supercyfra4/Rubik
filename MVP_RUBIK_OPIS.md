# MVP skanera i solvera kostki Rubika

## Cel projektu

Program realizuje wstępne MVP do projektu na studia:

- pobiera obraz z kamerki komputera,
- pozwala zeskanować wszystkie 6 ścian kostki Rubika przez obracanie kostki przed kamerą,
- wykrywa kolory 9 pól każdej ściany,
- rekonstruuje pełny stan kostki w pamięci,
- wyznacza sekwencję ruchów prowadzącą do ułożenia,
- zapisuje raport pomiarowy do pliku `scan_report.json`.

To nie jest jeszcze system produkcyjny odporny na każdy przypadek, ale jest to działające MVP, które spełnia rolę środowiska badawczego dla Etapu 2.

## Użyte technologie

### Python 3.14

Język aplikacji. Wybrany ze względu na szybkie prototypowanie i bogaty ekosystem do wizji komputerowej.

### OpenCV (`opencv-python`)

Biblioteka użyta do:

- odczytu obrazu z kamerki (`VideoCapture`),
- wyświetlania podglądu z siatką 3x3,
- preprocessingu obrazu,
- konwersji przestrzeni barw BGR -> HSV,
- rysowania interfejsu demonstracyjnego.

### NumPy

Użyte do:

- obliczania średnich kolorów z obszarów ROI,
- pracy na tablicach obrazu,
- obliczeń pomocniczych przy klasyfikacji kolorów.

### Kociemba (`kociemba`)

Biblioteka solvera kostki 3x3. Otrzymuje pełny stan kostki w standardowej notacji `URFDLB` i zwraca gotową sekwencję ruchów.

## Jak technicznie działa program

Program jest zapisany w pliku [main.py](/Users/kamilkukla/Desktop/RUBIK/Piotr Rubik/main.py).

### 1. Akwizycja danych

Program otwiera okno OpenCV i pokazuje podgląd na żywo. Program próbuje automatycznie wykryć całą widoczną ścianę kostki w kadrze, więc użytkownik nie musi utrzymywać kostki dokładnie w jednym stałym miejscu.

W aktualnej wersji ściany można skanować w dowolnej kolejności. Program identyfikuje ścianę na podstawie koloru centralnego pola, bo środek kostki nie zmienia swojego koloru.

Przy starcie aplikacja wykrywa dostępne kamery i pozwala wybrać urządzenie w prostym ekranie GUI, na przykład kamerę laptopa albo kamerę telefonu.

Założenie MVP:

- ściana ma być ustawiona możliwie prostopadle do kamery,
- podczas skanowania danej ściany użytkownik naciska `SPACJĘ`, aby zapisać lub zaktualizować próbkę danej ściany.

W ramach raportu można analizować warunki brzegowe:

- zmiany jasności pokoju,
- różne nasycenie barw,
- częściowe zasłonięcia dłonią,
- odchylenie kostki względem kamery,
- wpływ rozdzielczości kamery.

### 2. Przetwarzanie wstępne

Każda klatka przechodzi prosty pipeline:

1. Rozmycie Gaussa (`GaussianBlur`) w celu lekkiego odszumienia.
2. Konwersja z BGR do LAB i lokalne wyrównanie jasności kanału `L` przez CLAHE.
3. Powrót do BGR oraz konwersja do HSV.
4. Wykrycie największego czworokąta podobnego do ściany kostki.
5. Transformacja perspektywiczna tej ściany do widoku top-down.
6. Pobranie 9 regionów ROI z wnętrza pól siatki.
7. Obliczenie średniej wartości BGR, HSV i LAB dla każdego pola.

Dlaczego HSV?

- odcień (`H`) lepiej separuje barwę niż surowe RGB,
- nasycenie (`S`) i jasność (`V`) można wykorzystać do częściowej kompensacji zmian oświetlenia,
- klasyfikacja kolorów jest bardziej stabilna niż bezpośrednio w RGB.

### 3. Algorytm główny

Program stosuje podejście klasyczne, bez sieci neuronowej.

#### 3.1. Rozpoznanie koloru

Detekcja działa w dwóch warstwach:

- reguły HSV dla typowych przedziałów kolorów kostki,
- fallback oparty o prostą metrykę odległości od referencyjnych punktów kolorów.

Osobno obsługiwany jest kolor biały, bo jego najważniejszą cechą jest niskie nasycenie i wysoka jasność, a nie sam odcień.

#### 3.2. Detekcja AR na żywo

Każde z 9 pól jest kolorowane w overlayu AR od razu po wykryciu. Overlay jest rysowany na wykrytej ścianie kostki, a nie tylko w jednym sztywnym miejscu kadru. To pozwala wizualnie ocenić, czy algorytm czyta aktualną ścianę poprawnie jeszcze przed zapisaniem.

#### 3.3. Identyfikacja ściany po środku

Po naciśnięciu `SPACJI` program patrzy na kolor środkowego pola i zapisuje ścianę pod tym identyfikatorem.

Przykład:

- środek biały -> ściana `W`,
- środek zielony -> ściana `G`.

Jeżeli użytkownik ponownie zeskanuje ścianę o tym samym kolorze środka, poprzedni zapis jest nadpisywany.

#### 3.4. Korekcja obrotu ścian

Po zebraniu wszystkich 6 ścian program sprawdza automatycznie możliwe obroty każdej ściany:

- `0 stopni`
- `90 stopni`
- `180 stopni`
- `270 stopni`

Następnie buduje kandydatów pełnego stanu kostki i sprawdza, które orientacje są zgodne z solverem `kociemba`.

W praktyce oznacza to, że jeżeli jedna ściana zostanie zeskanowana obrócona względem innej, program próbuje sam odtworzyć poprawną orientację.

#### 3.5. Rekonstrukcja stanu kostki

Program używa standardowego mapowania kolorów do solvera:

- `W -> U`
- `R -> R`
- `G -> F`
- `Y -> D`
- `O -> L`
- `B -> B`

Na tej podstawie budowany jest pojedynczy 54-znakowy string w kolejności:

`U + R + F + D + L + B`

Ten string jest wejściem do solvera `kociemba`.

#### 3.6. Walidacja

Program sprawdza, czy każdy z 6 kolorów występuje dokładnie 9 razy. Jeżeli nie, zgłasza błąd i sugeruje ponowne skanowanie.

To jest podstawowa walidacja poprawności odczytu.

#### 3.7. Tryb review i ręczna korekta

Po zeskanowaniu 6 ścian aplikacja nie zamyka się od razu. Przechodzi do trybu review, w którym:

- wyświetla pełną siatkę kostki,
- pokazuje wyznaczone rozwiązanie,
- pozwala ręcznie poprawić pojedyncze pola,
- zapisuje raport dopiero po potwierdzeniu.

### 4. Wyjście programu

Program generuje dwa typy wyjścia:

#### Wyjście dla użytkownika

- okno GUI zamiast samej konsoli,
- podgląd z kamery i siatką skanowania,
- kolorowany overlay AR dla każdego z 9 pól,
- wybór urządzenia kamery przy uruchomieniu,
- pełna siatka kostki widoczna w oknie,
- tryb ręcznej korekty kolorów,
- finalny stan kostki dla solvera,
- sekwencję ruchów rozwiązujących kostkę.

Przykładowy typ rozwiązania:

`R U R' U' F2 ...`

#### Wyjście do dokumentacji badawczej

Plik [scan_report.json](/Users/kamilkukla/Desktop/RUBIK/Piotr Rubik/scan_report.json) zawiera:

- czas rozpoczęcia,
- listę zeskanowanych ścian,
- średnią jasność i nasycenie dla każdej ściany,
- wynik klasyfikacji dla każdej ściany,
- średnią i minimalną pewność klasyfikacji,
- finalny string stanu kostki,
- długość rozwiązania i sekwencję ruchów.

## Jak moduły mapują się na wymagania z Etapu 2

### Akwizycja i zrozumienie danych

Moduł:

- kamera + podgląd live,
- ręczne skanowanie 6 ścian,
- zapis parametrów jasności i nasycenia do raportu.

Co można badać:

- jak zmienia się skuteczność odczytu przy słabym i mocnym świetle,
- wpływ ustawienia kostki pod kątem,
- wpływ różnych kamer i rozdzielczości.

### Przetwarzanie wstępne

Moduł:

- blur Gaussa,
- konwersja HSV,
- uśrednianie ROI.

Co można badać:

- skuteczność bez blur vs z blur,
- porównanie HSV vs RGB,
- wpływ rozmiaru ROI i marginesu przy pobieraniu próbek.

### Algorytm główny i ewaluacja wstępna

Moduł:

- klasyfikacja kolorów przez reguły HSV + fallback,
- identyfikacja ściany po kolorze środka,
- brute-force orientacji ścian z walidacją przez solver,
- kontrola liczności kolorów,
- solver Kociemba.

Co można mierzyć:

- poprawność klasyfikacji pól,
- odsetek skanów zakończonych poprawną rekonstrukcją,
- liczbę błędnych rekonstrukcji przez złe kolory.

### Wyjście i pomiary

Moduł:

- wynik widoczny bezpośrednio w oknie aplikacji,
- raport JSON do dalszej analizy.

Przykładowe metryki do raportu:

- `accuracy pól` = liczba poprawnie rozpoznanych pól / 54,
- `scan success rate` = liczba poprawnych rekonstrukcji / liczba prób,
- `false classification count` = liczba pól z błędną etykietą,
- `mean confidence` i `min confidence`,
- czas skanowania 6 ścian,
- długość rozwiązania zwróconego przez solver.

## Ograniczenia obecnego MVP

- Automatyczna detekcja ściany opiera się na klasycznej analizie konturów, więc może gubić się przy bardzo słabym kontraście tła.
- Brak śledzenia stabilności kilku kolejnych klatek przed akwizycją.
- Korekcja perspektywy jest uproszczona i zależy od jakości wykrytego konturu ściany.
- Brak uczenia maszynowego lub segmentacji semantycznej.
- Program zakłada standardowy układ kolorów kostki `W/R/G/Y/O/B`.
- Program zakłada, że skanowane ściany należą do jednej rzeczywistej kostki i nie ma dużych błędów klasyfikacji kolorów.

## Propozycje rozwoju

Najbardziej sensowne kolejne kroki:

1. automatyczne wykrywanie kwadratu ściany i homografia do widoku top-down,
2. stabilizacja odczytu z kilku klatek zamiast pojedynczej,
3. adaptacyjna normalizacja światła,
4. półautomatyczna walidacja orientacji ścian,
5. zapis datasetu przykładowych klatek do eksperymentów porównawczych,
6. panel ewaluacyjny z agregacją wyników wielu prób.

## Uruchomienie

```bash
.venv/bin/python main.py
```

Sterowanie:

- `SPACJA` - zapis aktualnej ściany,
- `R` - reset całego skanowania,
- `Q` - wyjście.
