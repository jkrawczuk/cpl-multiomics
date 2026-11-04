# Protokół obliczeń Firehose LGG — wersja 1

Status: zatwierdzony do wykonania 1 listopada 2026; konfiguracja, podziały
oraz hashe zostaną zapisane przed uczeniem. Dokument dotyczy nowego przebiegu,
nie zmienia historycznego plan.md ani wcześniejszych wyników.

## Pytanie i dane

Porównujemy CPL na pełnej puli cech po QC z top-2000 wariancją i top-2000
ANOVA w każdej z pięciu omik. Nie zakładamy przewagi jakościowej żadnej metody.
TCGA-LGG Firehose: 505 pacjentów, 242 G2=0 i 263 G3=1, jeden obiekt na pacjenta.
Pula QC: mRNA 20 222, metylacja 347 813, miRNA 853, CNA 24 776, mutacje 14 455;
razem 408 119. W każdym wariancie redukcji 8853 cechy.
Źródło i ograniczenia: data-preparation.md. Mutacja 0 oznacza brak wpisu MAF,
nie potwierdzony pomiar wild-type. QC kohortowe jest już ustalone; nie opisujemy
go jako dopasowanego wewnątrz CV. Podczas badania nie zmieniamy kohorty ani QC.

## Warianty i przetwarzanie

- full: wszystkie cechy wspólnej puli QC.
- variance: top-min(2000,p) wariancją populacyjną, ddof=0, osobno każda omika.
- anova: top-min(2000,p) według ANOVA F, osobno każda omika.

Oba rankingi mają identyczne pule i budżety. Ranking przed standaryzacją,
wyłącznie na bieżącym treningu. Remisy rozstrzyga indeks źródłowy. ANOVA:
cecha stała w treningu ma wynik 0, różne stałe wartości w dwóch klasach i brak
wariancji wewnątrz klas dają +inf. Wariancja/ANOVA nie dodają filtrów HM27,
średniej, FDR ani PCA. MiRNA ma mniej niż 2000 cech, więc pozostaje w całości.
StandardScaler: średnia i skala tylko z bieżącego treningu; zerowa wariancja
treningowa ma skalę 1. Selekcję i skaler współdzielimy między C wyłącznie
w obrębie tego samego treningu, nigdy między foldami.

## CV, dobór C, solver

Zewnętrzna stratyfikowana 5-fold CV, trzy powtórzenia, ziarna
20261101, 20261102, 20261103. Wewnętrzna stratyfikowana 3-fold CV;
ziarno 20261201+100*repeat+fold. Identyczne podziały wszystkich wariantów.
Każdy pacjent testowy raz na powtórzenie; trening zewnętrzny 404, test 101.
C={4,8,16,24}. Dla każdego z pięciu modeli omicznych i konkatenacji osobno
wybieramy największą średnią accuracy wewnętrznej CV; remis do 1e-12
rozstrzyga mniejsze C. Refit na całym treningu zewnętrznym z ponowną selekcją
oraz skalowaniem, bez dostępu do zewnętrznych etykiet w doborze C.

WarmStartColumnGenerationCPL, balanced, batch_size=32, max_rounds=1000,
time_limit=1800 s na fit, pricing_tolerance=gap_tolerance=1e-8, threads=1.
Każdy zaakceptowany fit ma niezależne sprawdzenie dualne względem całego
wejścia. Nie używamy checkpointów exploratory. 15×3×6×(3×4+1)=3510 fitów:
3240 wewnętrznych i 270 refitów. Dwa procesy robocze, po jednym wątku
BLAS/HiGHS; nowy proces na zadanie wariant–fold.

## Integracja i miary

Główne integracje: konkatenacja, większość 3 z 5, średnia f/L1, średnia f/L2.
Reguły późnej integracji korzystają z tych samych pięciu modeli z ich własnym C.
Brak uczenia wag, kalibracji, strojenia progu albo kombinacji C pod agregację.
Normy współczynników bez interceptu, w standaryzowanych cechach treningowych;
intercept pozostaje w f. Norma 0 wnosi 0 do znormalizowanego wyniku, zachowuje
zwykły głos w większości. Score większości: udział głosów G3 minus 0,5.
Decyzja przy score>=0. Wyniki ciągłe nie są prawdopodobieństwami.

Główna miara i kryterium C: accuracy. Dodatkowo F1 dla G3 i AUROC.
Metryki najpierw osobno na każdym z 15 zewnętrznych testów, potem średnia
oraz opisowe SD. SD nie jest CI; nie deklarujemy równoważności z małej różnicy.
Zapisujemy również treningowe metryki, aktywne cechy |w|>1e-8, liczby
pacjentów i macierze pomyłek. Główne kontrasty to full vs każda redukcja przy
tej samej integracji, na wspólnych foldach. Pojedyncze omiki raportujemy osobno.

Dla większości: zgodność 5:0, 4:1, 3:2, liczebność i poprawność, osobno
wskazania G2/G3. Zestawienia na każde powtórzenie po 505 predykcji OOF;
1515 predykcji nie jest 1515 niezależnymi pacjentami. Żadnego wyboru progu
odrzucania na podstawie testów. Nie łączymy score różnych modeli/foldów
w jeden AUROC. Badanie poprzedziło exploratory na tej kohorcie, dlatego
nowe ziarna i nested CV nie stanowią niezależnej walidacji zewnętrznej.

## Pomiary i artefakty

Osobno mierzymy odczyt, selekcję, skalowanie, fit, certyfikację, predykcję,
agregację, zapis i pełny czas zadania/przebiegu. RSS: bieżący proces,
bez dzieci, z próbkowaniem i szczytem; nie utożsamiamy sumy faz z czasem
ściennym równoległego przebiegu. Rzeczywisty koszt strojenia obejmuje wszystkie C.

Zapisujemy konfigurację, źródła i hashe, podziały, statystyki i indeksy selekcji,
skalery, wszystkie modele, dualne świadectwa, historie rund LP oraz score.
Wznowienie sprawdza niezmienne wejścia; ukończonego czasu nie nadpisujemy.
Weryfikacja: replay wszystkich modeli z surowych danych, odtworzenie wyboru C,
metryk i agregacji; ponowne pełne pricing dla zewnętrznych modeli.

Wyniki: results/paper/lgg-firehose-final-v1/. Nowy polski raport:
report/firehose-v1/report.tex i zbudowany report.pdf, z PDF-ami wykresów.
Dwie główne tabele: 12 wierszy jakości (3 warianty×4 integracje) oraz koszty.
Szczegóły pojedynczych omik i diagnostyka w dodatku. Manuskrypt nie powstaje.

## Obsługa statusu numerycznego HiGHS przed właściwym przebiegiem

Pierwszą próbę przerwano, gdy addCols zwrócił kWarning dla małych
współczynników macierzy. Próba jest zachowana osobno jako aborted i nie
jest źródłem modeli właściwego przebiegu. Backend dopuszcza teraz ten
status wyłącznie przy dodawaniu kolumn, zapisuje go w historii i nadal
wymaga niezmienionej certyfikacji względem oryginalnego pełnego wejścia.
Nie podnosimy tolerancji, nie pomijamy cenowania cech. Test regresyjny,
pełny zestaw 70 testów oraz smoke test przeszły przed nowym startem.
