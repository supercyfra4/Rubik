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

## 20. Technicznie: z czego sklada sie kod

Calosc logiki programu znajduje sie w pliku `main.py`. Kod jest podzielony funkcjonalnie na kilka warstw:

- konfiguracja i stale,
- struktury danych,
- obsluga kamery i okna OpenCV,
- preprocessing obrazu,
- ekstrakcja danych z siatki 3x3,
- klasyfikacja kolorow,
- rekonstrukcja stanu kostki i solver,
- UI skanowania i review,
- zapis raportu.

### 20.1. Uzyte biblioteki

Program korzysta z trzech glownych bibliotek:

- `opencv-python (cv2)` - obsluga kamery, przetwarzanie obrazu, rysowanie interfejsu,
- `numpy` - operacje na tablicach obrazu i obliczenia srednich wartosci,
- `kociemba` - solver kostki Rubika, ktory przyjmuje stan kostki i zwraca sekwencje ruchow.

Dodatkowo wykorzystywane sa:

- `json` - zapis raportow,
- `time` - znaczniki czasu,
- `pathlib.Path` - obsluga sciezek do plikow,
- `dataclasses` - czytelna definicja struktur danych,
- `itertools.product` - brute-force orientacji scian.

### 20.2. Stale i konfiguracja

Na poczatku pliku zdefiniowane sa stale:

- `WINDOW_NAME` - nazwa okna OpenCV,
- `REPORT_PATH`, `REPORTS_DIR` - sciezki do raportow,
- `EXPERIMENT_CONFIG_PATH`, `GROUND_TRUTH_PATH` - pliki konfiguracyjne,
- `DISPLAY_FRAME_SIZE` - docelowy rozmiar roboczy klatki,
- `FACE_ORDER`, `COLOR_ORDER` - kolejnosc scian i kolorow,
- `COLOR_TO_FACE`, `FACE_TO_COLOR` - mapowanie kolorow na sciany solvera,
- stale kolorystyczne i czcionki do rysowania UI.

To sa elementy, ktore definiuja zachowanie calego programu bez rozbijania go na osobny plik konfiguracyjny aplikacji.

### 20.3. Struktury danych

W kodzie sa trzy podstawowe dataclass:

- `StickerReading`
- `FaceCapture`
- `ScanReport`

`StickerReading` przechowuje odczyt jednego pola:

- `bgr`
- `hsv`
- `lab`
- `color_code`
- `confidence`

`FaceCapture` przechowuje zapis jednej calej sciany:

- kolor srodka,
- liste 9 stickerow,
- czas zapisu,
- srednia jasnosc i nasycenie.

`ScanReport` to kontener na caly raport badawczy:

- metadane eksperymentu,
- dane proby,
- wszystkie zapisane capture,
- wynik klasyfikacji,
- dane solvera,
- metryki,
- notatki.

Jest tez `ReviewState`, ktory sluzy tylko do obslugi trybu review:

- aktualne sciany,
- rozwiazanie,
- cube state,
- blad,
- indeks wybranej sciany,
- indeks zaznaczonego pola.

## 21. Technicznie: przeplyw wykonania programu

Glowny punkt startowy to funkcja `main()`. Jej rola jest bardzo prosta:

- uruchamia `run_app()`,
- przechwytuje `KeyboardInterrupt`,
- zamyka okna OpenCV przy bledzie lub przerwaniu.

Wlasciwa logika zaczyna sie w `run_app()`.

### 21.1. `run_app()`

To glowna funkcja sterujaca calym programem. Robi kolejno:

1. konfiguruje logowanie OpenCV,
2. tworzy okno i ustawia jego rozmiar,
3. tworzy obiekt raportu `ScanReport`,
4. laduje `experiment_config.json`,
5. opcjonalnie laduje `ground_truth_faces.json`,
6. uruchamia ekran wyboru kamery,
7. przechodzi do skanowania,
8. po zebraniu 6 scian uruchamia review,
9. zapisuje raport.

To jest centralny "kontroler" aplikacji.

### 21.2. `choose_camera_index_ui()`

Ta funkcja odpowiada za pierwszy ekran programu. Najpierw korzysta z `list_available_cameras()`, aby sprawdzic, ktore indeksy kamer sa aktywne. Potem rysuje proste menu wyboru kamery i reaguje na klawisze:

- strzalki,
- `W/S`,
- `ENTER`,
- `Q/ESC`,
- zamkniecie okna.

Technicznie to zwykle okno OpenCV, na ktorym recznie rysowane sa prostokaty i teksty.

### 21.3. `capture_faces()`

To glowna petla skanowania. Dziala tak:

- otwiera kamere,
- w petli czyta kolejne klatki,
- standaryzuje klatke przez `standardize_frame()`,
- pobiera odczyt 9 pol przez `extract_center_face()`,
- rysuje UI przez `draw_scan_ui()`,
- reaguje na `SPACJA`, `R`, `ENTER`, `Q`, `ESC`.

Po `SPACJI` tworzony jest `FaceCapture`, a jego dane sa dopisywane do raportu.

Po `ENTER`, jesli zeskanowano 6 scian, funkcja zwraca dane do `run_app()`.

## 22. Technicznie: obsluga kamery i klatki

### 22.1. `configure_opencv_logging()`

Ta funkcja wycisza logi OpenCV, zeby ograniczyc komunikaty z backendow video.

### 22.2. `open_camera_capture()`

Na Windows program probuje otwierac kamery przez `CAP_DSHOW` (`DirectShow`), co ogranicza problemy z niektorymi backendami i komunikatami diagnostycznymi.

### 22.3. `standardize_frame()`

Ta funkcja jest bardzo wazna z punktu widzenia spojnosc UI. Nie rozciaga obrazu na sile, tylko:

- oblicza skale z zachowaniem proporcji,
- zmienia rozmiar obrazu,
- wkleja go na tlo o stalej wielkosci `1280x720`.

Dzieki temu na roznych kamerach uklad elementow jest taki sam, a sam obraz nie jest zdeformowany.

### 22.4. `window_was_closed()`

Sprawdza, czy uzytkownik zamknal okno systemowym `X`. To pozwala traktowac zamkniecie okna tak samo jak `Q`.

## 23. Technicznie: preprocessing

Preprocessing jest realizowany glownie przez dwie funkcje:

- `normalize_frame()`
- `gray_world_balance()`

### 23.1. `normalize_frame()`

To glowna funkcja przetwarzania obrazu przed klasyfikacja. Wykonuje:

1. `GaussianBlur(frame, (5,5), 0)`
2. balans bieli przez `gray_world_balance()`
3. konwersje do `LAB`
4. CLAHE na kanale `L`
5. powrot do `BGR`
6. dodatkowo konwersje do `HSV`

Funkcja zwraca jednoczesnie:

- `normalized_bgr`
- `hsv`
- `normalized_lab`

To pozwala klasyfikatorowi pracowac na kilku przestrzeniach barw naraz.

### 23.2. `gray_world_balance()`

To prosta implementacja normalizacji balansu bieli:

- liczone sa srednie wartosci kanalow,
- wyznaczana jest wspolna wartosc szarosci,
- kazdy kanal jest skalowany tak, aby zblizyc srednie do wspolnej wartosci.

To nie jest zaawansowany balans bieli, ale na etapie POC wystarcza jako szybka kompensacja roznych dominant barwnych.

## 24. Technicznie: lokalizacja i ekstrakcja pola

### 24.1. `build_center_grid()`

Ta funkcja wyznacza 9 prostokatow siatki 3x3 na srodku obrazu. Rozmiar pola zalezy od wymiarow klatki, ale jest liczony deterministycznie.

To oznacza, ze program nie wykrywa kostki w calej scenie. Zalozenie jest prostsze: uzytkownik ustawia sciane kostki w stalym obszarze.

### 24.2. `extract_stickers_from_rects()`

To funkcja, ktora:

- bierze wyliczone prostokaty,
- wykonuje preprocessing calej klatki,
- dla kazdego prostokata wycina wewnetrzny margines ROI,
- liczy srednie wartosci BGR, HSV i LAB,
- uruchamia klasyfikacje przez `classify_color()`,
- zwraca liste `StickerReading`.

### 24.3. `extract_center_face()`

To wygodna funkcja laczaca dwa kroki:

- budowe siatki,
- ekstrakcje stickerow.

Oprocz listy odczytow zwraca tez wielokaty potrzebne do rysowania overlayu.

## 25. Technicznie: klasyfikacja kolorow

Najwazniejsza funkcja logiczna to `classify_color()`.

Jej dzialanie jest wieloetapowe:

1. pobiera srednie wartosci `BGR`, `HSV`, `LAB`,
2. liczy pomocnicze cechy, np. roznice miedzy kanalami,
3. sprawdza reguly dla prostych przypadkow,
4. sprawdza dodatkowe warunki dla trudnych klas,
5. jesli trzeba, uruchamia fallback oparty na scorowaniu.

To nie jest model uczony, tylko klasyfikator ekspercki.

Najwazniejsze decyzje:

- bialy jest rozpoznawany glownie po wysokiej jasnosci i niskim nasyceniu,
- zielony i niebieski po dominacji odpowiednich kanalow,
- zolty po polaczeniu wysokiego czerwonego i zielonego oraz slabszego niebieskiego,
- czerwony i pomaranczowy sa rozrozniane bardziej szczegolowo, z wykorzystaniem `hue`, relacji kanalow oraz `LAB`.

Na koncu funkcja zwraca:

- kod koloru,
- confidence.

## 26. Technicznie: rysowanie UI

Wizualna warstwa programu jest w calosci rysowana recznie przez OpenCV.

Najwazniejsze funkcje:

- `draw_polygon_overlay()`
- `draw_face_preview()`
- `draw_cube_net()`
- `draw_scan_ui()`
- `draw_review_ui()`

### 26.1. `draw_polygon_overlay()`

Koloruje na polprzezroczysto 9 pol analizowanej siatki zgodnie z aktualna predykcja.

### 26.2. `draw_face_preview()`

Rysuje mala siatke 3x3 dla jednej sciany.

### 26.3. `draw_cube_net()`

Rysuje cala rozwinięta siatke kostki po prawej stronie okna. To pozwala na bieżąco obserwowac, ktore sciany zostaly juz zapisane.

### 26.4. `draw_scan_ui()`

Buduje ekran skanowania:

- podglad z overlayem,
- stan zapisanych scian,
- infobox z instrukcjami i `CENTER BGR`.

### 26.5. `draw_review_ui()`

Buduje ekran review:

- panel po lewej stronie,
- instrukcje sterowania,
- podglad calej siatki kostki,
- rozwiazanie albo komunikat bledu.

## 27. Technicznie: rekonstrukcja stanu kostki

Po zeskanowaniu 6 scian program przechodzi od rozpoznanych kolorow do stanu kostki.

Najwazniejsze funkcje:

- `build_face_results()`
- `build_cube_state()`
- `orient_results()`
- `evaluate_faces()`

### 27.1. `build_face_results()`

Buduje wynik dla kazdej sciany na podstawie zapisanych `FaceCapture`.

Logika:

- bierze sciane po kolorze srodka,
- mapuje kolory na etykiety solvera,
- wymusza poprawna etykiete centrum,
- tworzy reprezentacje 9 pol.

### 27.2. `build_cube_state()`

Laczy 6 scian w jeden string 54 znakow zgodnie z kolejnoscia `U R F D L B`.

To jest dokladnie format, ktorego oczekuje biblioteka `kociemba`.

### 27.3. `orient_results()`

To funkcja od brute-force orientacji. Dla kazdej sciany sprawdza wszystkie 4 obroty i testuje kombinacje:

- `0`
- `90`
- `180`
- `270`

Jesli znajdzie konfiguracje akceptowana przez solver, zapisuje notatki diagnostyczne i zwraca poprawiona orientacje.

### 27.4. `evaluate_faces()`

To glowna funkcja walidacji i rozwiazywania.

Najpierw probuje bezposrednio:

- zlozyc `cube_state`,
- uruchomic `kociemba.solve()`.

Jesli to sie nie uda, przechodzi do `orient_results()`.

Jesli brute-force odzyska poprawna orientacje:

- aktualizowany jest wynik,
- zapisuje sie `solution`,
- raport dostaje status `ok`.

Jesli nie:

- raport dostaje status `invalid_state`,
- zapisuje sie komunikat bledu,
- review nadal dziala.

## 28. Technicznie: review i reczna korekta

Tryb review jest obslugiwany przez:

- `ReviewState`
- `build_review_state()`
- `handle_review_key()`
- `draw_review_ui()`

`build_review_state()` tworzy poczatkowy stan review na podstawie capture.

`handle_review_key()` obsluguje:

- poruszanie po polach,
- zmiane sciany,
- reczna edycje koloru,
- wyjscie z review,
- powrot do skanowania.

Po kazdej recznej zmianie funkcja od razu ponownie uruchamia `evaluate_faces()`, dzieki czemu wynik solvera i blad stanu sa aktualizowane na biezaco.

## 29. Technicznie: raportowanie i pliki JSON

Raportowanie opiera sie glownie na:

- `load_optional_json()`
- `normalize_ground_truth_faces()`
- `attach_metrics()`
- `build_report_paths()`
- `ScanReport.save()`

### 29.1. `load_optional_json()`

Bezpiecznie laduje opcjonalne pliki JSON, np. konfiguracje eksperymentu.

### 29.2. `normalize_ground_truth_faces()`

Sprawdza, czy ground truth ma oczekiwany format 6 scian po 9 etykiet kazda.

### 29.3. `attach_metrics()`

Buduje metryki raportu:

- liczbe capture,
- srednia confidence,
- preprocess_variant,
- ewentualnie metryki klasyfikacji, jesli istnieje ground truth.

### 29.4. `build_report_paths()`

Tworzy dwie sciezki:

- jedna do `scan_report.json`,
- druga do zarchiwizowanego pliku w `reports/`.

Nazwa raportu zawiera:

- `trial_id`,
- `scene_label`,
- `lighting_condition`,
- timestamp.

### 29.5. `ScanReport.save()`

Serializuje raport do JSON i zapisuje go na dysk.

## 30. Technicznie: metryki i analiza badan

Jesli dostepny jest `ground_truth_faces.json`, program moze policzyc metryki przez:

- `compute_multiclass_metrics()`

Ta funkcja zwraca m.in.:

- liczbe wszystkich stickerow,
- liczbe poprawnych i blednych klasyfikacji,
- `sticker_accuracy`,
- `face_accuracy`,
- confusion matrix,
- `tp`, `fp`, `fn` dla klas.

To jest techniczna podstawa waszych badan opisanych w sprawozdaniu.

## 31. Ostatnia checklista przed zajeciami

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
