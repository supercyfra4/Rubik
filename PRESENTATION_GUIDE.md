# Rubik Scanner - przewodnik do prezentacji

Ten dokument opisuje praktycznie, jak dziala program, co robi na kazdym etapie oraz jak o nim opowiadac podczas prezentacji projektu. Celem jest szybkie przygotowanie sie do rozmowy z prowadzacym bez wchodzenia za kazdym razem w caly kod.

## 1. Co robi program

Program sluzy do skanowania kolorow kostki Rubika za pomoca kamery. Uzytkownik pokazuje kolejno sciany kostki przed kamera, a aplikacja:

- pobiera obraz z kamery,
- analizuje 9 pol widocznej sciany,
- rozpoznaje kolor kazdego pola,
- zapisuje zeskanowane sciany,
- probuje zrekonstruowac caly stan kostki,
- jesli to mozliwe, wyznacza rozwiazanie,
- zapisuje raport do pliku JSON.

W wersji projektowej program sluzy nie tylko do "ulozenia kostki", ale przede wszystkim jako stanowisko badawcze do sprawdzania, jak dobrze algorytm rozpoznaje kolory w roznych warunkach oswietlenia.

## 2. Jak wyglada typowy przebieg uzycia

Przebieg programu w praktyce wyglada tak:

1. Uzytkownik uruchamia program.
2. Program wykrywa dostepne kamery i pokazuje ekran wyboru urzadzenia.
3. Po wybraniu kamery otwierany jest widok skanowania.
4. Na srodku obrazu widoczna jest siatka 3x3, do ktorej nalezy ustawic jedna sciane kostki.
5. Program na zywo rozpoznaje kolory widocznych pol i koloruje je w overlayu.
6. Po nacisnieciu `SPACJI` aktualna sciana zostaje zapisana.
7. Po zeskanowaniu 6 scian uzytkownik naciska `ENTER`, aby przejsc do widoku review.
8. W review mozna recznie poprawic blednie rozpoznane pola.
9. Program probuje odtworzyc pelny stan kostki i, jesli jest to mozliwe, wyswietla rozwiazanie.
10. Wynik zostaje zapisany do `scan_report.json` oraz do osobnego pliku w katalogu `reports/`.

## 3. Co widzi uzytkownik podczas skanowania

Podczas skanowania program pokazuje kilka elementow interfejsu:

- podglad z kamery,
- centralna siatke 3x3, w ktorej powinna znalezc sie sciana kostki,
- overlay kolorow rozpoznanych przez algorytm,
- miniaturowa siatke juz zapisanych scian,
- panel informacyjny "Tryb skanowania".

W panelu informacyjnym wyswietlane sa:

- aktualny kolor srodkowego pola,
- instrukcje obslugi,
- lista juz zapisanych scian,
- informacja o preprocessingu,
- wartosc `CENTER BGR` dla srodkowego pola.

## 4. Klawisze i obsluga programu

### Ekran wyboru kamery

- `W` / `S` lub strzalki - zmiana kamery
- `ENTER` - zatwierdzenie wyboru
- `Q`, `ESC` lub zamkniecie okna `X` - wyjscie z programu

### Tryb skanowania

- `SPACJA` - zapis aktualnej sciany
- `R` - wyczyszczenie wszystkich zapisanych scian
- `ENTER` - przejscie do review po zeskanowaniu 6 scian
- `Q`, `ESC` lub zamkniecie okna `X` - wyjscie z programu

### Tryb review

- `[` i `]` - zmiana aktualnej sciany
- strzalki - poruszanie zaznaczeniem po polach
- `W`, `R`, `G`, `Y`, `O`, `B` - reczna zmiana koloru zaznaczonego pola
- `S` - powrot do skanowania
- `ENTER` - zapis raportu
- `Q`, `ESC` lub zamkniecie okna `X` - wyjscie z programu

## 5. Jak program analizuje obraz

Program nie korzysta z sieci neuronowej. Zastosowano klasyczne podejscie oparte na analizie barw.

Przetwarzanie jednej klatki wyglada tak:

1. Pobierana jest klatka z kamery.
2. Klatka jest standaryzowana do stalego rozmiaru roboczego `1280x720`.
3. Zachowywane sa proporcje obrazu, a ewentualne puste miejsce uzupelniane jest tlem.
4. Na srodku obrazu wyznaczana jest siatka 3x3.
5. Dla kazdego z 9 pol wycinany jest mniejszy obszar ROI.
6. Na obrazie wykonywany jest preprocessing.
7. Dla kazdego pola liczone sa srednie wartosci kolorow.
8. Algorytm przypisuje najbardziej prawdopodobny kolor.

## 6. Co robi preprocessing

W programie uzywany jest jeden ustalony wariant preprocessingu:

- `GaussianBlur`
- `gray-world balance`
- `CLAHE` na kanale jasnosci w przestrzeni `LAB`

Znaczenie tych krokow:

- `GaussianBlur` ogranicza drobny szum obrazu,
- `gray-world balance` normalizuje balans bieli,
- `CLAHE` poprawia lokalna jasnosc i kontrast.

Ten etap ma zwiekszyc stabilnosc odczytu kolorow, szczegolnie przy slabszym oswietleniu.

## 7. Jak rozpoznawany jest kolor

Po preprocessingu dla kazdego pola obliczane sa srednie wartosci w przestrzeniach:

- `BGR`
- `HSV`
- `LAB`

Na tej podstawie program uruchamia klasyfikator regułowy. Dziala on tak:

- dla najlatwiejszych przypadkow stosowane sa bezposrednie reguly oparte na jasnosci, nasyceniu i dominujacym kanale,
- dla trudniejszych przypadkow, szczegolnie `czerwony` kontra `pomaranczowy`, uzywane sa dodatkowe warunki na odcieniu i relacjach kanalow,
- jesli wczesniejsze reguly nie daja jasnej odpowiedzi, uruchamiany jest fallback oparty na prostym porownaniu odleglosci od prototypowych kolorow.

Program zwraca:

- etykiete koloru,
- wartosc `confidence`, czyli przyblizona pewnosc decyzji.

## 8. Dlaczego srodek sciany jest tak wazny

W kostce Rubika srodkowy sticker kazdej sciany nie zmienia swojej przynaleznosci do danej strony. Program wykorzystuje to do identyfikacji sciany.

Przyklad:

- jesli srodkowe pole zostanie rozpoznane jako `W`, program traktuje cala sciane jako `U`,
- jesli srodkowe pole zostanie rozpoznane jako `G`, program traktuje ja jako `F`.

To oznacza, ze poprawny odczyt centrum ma kluczowe znaczenie. Jesli srodek zostanie sklasyfikowany blednie, cala sciana moze trafic pod zla etykieta.

## 9. Co dzieje sie po nacisnieciu SPACJI

Po nacisnieciu `SPACJI` program:

- odczytuje aktualne 9 pol,
- zapamietuje kolor srodka,
- zapisuje surowe dane kolorystyczne dla wszystkich stickerow,
- zapisuje srednia jasnosc, nasycenie i pewnosc odczytu,
- dopisuje wynik do raportu.

Jesli dana sciana zostanie zeskanowana ponownie, poprzedni wpis o tym samym kolorze srodka zostaje nadpisany.

## 10. Jak powstaje pelny stan kostki

Po zebraniu 6 scian program buduje reprezentacje calej kostki.

Mapowanie kolorow jest stale:

- `W -> U`
- `R -> R`
- `G -> F`
- `Y -> D`
- `O -> L`
- `B -> B`

Nastepnie wszystkie sciany sa skladane w jeden ciag 54 znakow w kolejnosci:

- `U`
- `R`
- `F`
- `D`
- `L`
- `B`

Ten ciag jest przekazywany do solvera `kociemba`.

## 11. Po co jest brute-force orientacji

Czestym problemem jest to, ze uzytkownik dobrze pokazuje kolory, ale obraca cala sciane pod innym katem niz pozostale. Wtedy kolory sa poprawne, lecz lokalna orientacja naklejek nie zgadza sie z oczekiwaniem solvera.

Dlatego program ma dodatkowy mechanizm brute-force orientacji:

- bierze kazda z 6 scian,
- sprawdza jej obrot o `0`, `90`, `180` i `270` stopni,
- testuje wszystkie kombinacje obrotow,
- szuka takiej konfiguracji, dla ktorej solver uzna stan kostki za poprawny.

Jesli solver nie znajduje rozwiazania dla ukladu "wprost", program probuje odzyskac poprawny stan przez te obroty.

To bardzo wazne do wyjasnienia prowadzacemu, bo pokazuje, ze projekt uwzglednia realny problem z akwizycja danych, a nie tylko "idealny przypadek".

## 12. Czym jest review

Review to ekran recznej korekty po zeskanowaniu 6 scian.

W review mozna:

- podejrzec cala siatke kostki,
- sprawdzic, jakie kolory zostaly przypisane,
- poprawic pojedyncze pola,
- zobaczyc rozwiazanie, jesli stan jest poprawny,
- zapisac raport,
- wrocic do skanowania i zeskanowac cos jeszcze raz.

Review jest potrzebne z dwoch powodow:

- praktycznego, bo pozwala uratowac skan bez restartu programu,
- badawczego, bo pomaga porownac surowa predykcje z ocena czlowieka.

## 13. Co jest zapisywane do raportu

Program zapisuje raport w dwoch miejscach:

- biezacy plik `scan_report.json`,
- archiwalny plik w katalogu `reports/`.

Raport zawiera:

- metadane eksperymentu,
- opis proby, np. `trial_id` i warunki oswietlenia,
- liste zeskanowanych scian,
- surowe dane dla stickerow,
- wynik klasyfikacji,
- informacje o solverze,
- metryki, jesli dostepny jest ground truth,
- notatki diagnostyczne.

To jest podstawa do analizy badan i przygotowania sprawozdania.

## 14. Co oznacza `ground_truth_faces.json`

Jesli plik `ground_truth_faces.json` jest uzupelniony, program moze porownac swoja predykcje z poprawna odpowiedzia.

To pozwala policzyc:

- accuracy dla stickerow,
- accuracy dla calej sciany,
- confusion matrix,
- liczbe poprawnych i blednych klasyfikacji.

W badaniach oznacza to roznice miedzy:

- tym, co program przewidzial,
- a tym, co recznie uznano za prawde.

## 15. Jak opowiadac o projekcie prowadzacemu

Najprostsza i poprawna narracja jest taka:

1. To jest klasyczny prototyp wizyjny oparty na kamerze i OpenCV.
2. Program skanuje kolory jednej sciany kostki przez centralna siatke 3x3.
3. Obraz przechodzi preprocessing, a potem klasyfikacje kolorow na podstawie cech barwnych.
4. Po zeskanowaniu 6 scian system probuje odtworzyc caly stan kostki i wyznaczyc rozwiazanie.
5. Projekt sluzy rowniez jako srodowisko badawcze do analizy skutecznosci rozpoznawania kolorow w roznych warunkach oswietlenia.

Jesli padnie pytanie "dlaczego nie siec neuronowa?", bezpieczna odpowiedz brzmi:

- wybralismy podejscie klasyczne, bo na etapie POC zalezal nam na prostocie implementacji, szybkim testowaniu i latwej interpretacji bledow.

Jesli padnie pytanie "co jest najwiekszym problemem systemu?", poprawna odpowiedz brzmi:

- jakosc wejscia, zwlaszcza slabe oswietlenie, szum kamery i przesuniecia kolorow wynikajace z balansu bieli.

## 16. Jakie sa glówne ograniczenia programu

Program ma kilka waznych ograniczen:

- wymaga, aby kostka byla ustawiona w obrebie siatki 3x3,
- jest wrazliwy na slabe oswietlenie,
- moze mylic podobne kolory, zwlaszcza czerwony i pomaranczowy,
- bialy kolor bywa podatny na bledy przy ciemnym obrazie,
- nie wykrywa automatycznie geometrii kostki w calej scenie,
- nie korzysta z uczenia maszynowego.

Te ograniczenia warto umiec wymienic otwarcie, bo w projekcie badawczym to nie jest wada prezentacji, tylko dowod, ze rozumiecie problem.

## 17. Jak przygotowac demonstracje na zajecia

Przed zajeciami warto:

- sprawdzic, ktora kamera ma najlepszy obraz,
- ustawic stabilne oswietlenie,
- przygotowac kostke z dobrze widocznymi kolorami,
- otworzyc `experiment_config.json` z ustawionym `trial_id` i `lighting_condition`,
- miec gotowe 1-2 przyklady raportow w `reports/`,
- przejsc raz caly scenariusz od uruchomienia do review.

Najlepiej pokazac prowadzacemu:

- skan jednej lub dwoch scian na zywo,
- dzialanie overlayu,
- przejscie do review,
- przyklad recznej poprawki,
- zapis raportu,
- gotowy plik JSON z wynikami.

## 18. Co warto umiec powiedziec jednym zdaniem

Jesli bedzie malo czasu, najkrotsza sensowna wersja opisu projektu brzmi:

> Program wykorzystuje kamere i klasyczna analize obrazu do rozpoznawania kolorow scian kostki Rubika, zapisuje wyniki do raportu i pozwala badac, jak warunki oswietlenia wplywaja na skutecznosc klasyfikacji.

## 19. Najwazniejsze pliki w repozytorium

- `main.py` - glowny kod aplikacji
- `experiment_config.json` - opis aktualnej proby badawczej
- `ground_truth_faces.json` - opcjonalna poprawna odpowiedz do porownan
- `scan_report.json` - ostatni zapisany raport
- `reports/` - archiwum kolejnych raportow

## 20. Ostatnia checklista przed zajeciami

- Program sie uruchamia
- Kamera jest wykrywana
- `SPACJA` zapisuje sciane
- `ENTER` otwiera review po 6 scianach
- `S` w review wraca do skanowania
- `Q` i `X` zamykaja program
- raport zapisuje sie do `scan_report.json`
- raport zapisuje sie do `reports/`
- wiecie, jak wytlumaczyc preprocessing
- wiecie, jak wytlumaczyc brute-force orientacji
- wiecie, co jest predykcja, a co adnotacja

Jesli umiecie spokojnie przejsc przez punkty 1-20, to jestescie przygotowani do przedstawienia programu.
