# Датасети, де людина далеко від камери: дрони, широкий кадр, атомарні дії (фокус: UAV-Human, AVA)

**Головне.** Найкращий варіант — **UAV-Human**. У ньому є клас `A125: smoke` і 13 схожих дій, людина там приблизно в 10 разів дрібніша, ніж у вашому Kinetics/HMDB. Завантаження пряме, без форми. Можна взяти лише потрібні класи: це 4,4 ГБ замість 43,8 ГБ, перевірено.

**AVA** дає лише «середньо-далеких» курців. Це фонові персонажі у фільмах з роздільністю 480p, на камери спостереження вони не схожі. Серед інших датасетів цієї групи паління або немає зовсім, або воно лише великим планом.

---

## 1. UAV-Human — РЕКОМЕНДУЮ №1 (навчання + тест)

**Що це:** SUTD (Singapore University of Technology and Design), Li et al., CVPR 2021.
- Сайт: https://sutdcv.github.io/uav-human-web/
- Репозиторій: https://github.com/sutdcv/UAV-Human
- Стаття: https://arxiv.org/abs/2104.00946

**Модальності:** RGB 1920×1080, night-vision 640×480, fisheye 640×480, depth та IR 640×576. Є 2D-скелет із 17 точок (порядок COCO); його отримали автоматичним pose-оцінювачем, вручну не розмічали.

**Зйомка (зі статті):**
- 119 суб'єктів, 45 локацій (вулиці, площі, кампуси, приміщення).
- День і ніч, 3 місяці.
- Дрон зависав на висоті 2–8 м.

**Паління:** клас **`A125: smoke`**, 150 RGB-кліпів від 108 суб'єктів. Кількості я порахувала з центрального каталогу офіційного zip.

**Схожі дії (кількість RGB-кліпів):**

| Клас | Кліпів |
|---|---|
| A000 drink | 175 |
| A001 eat snacks | 174 |
| A024 make a phone call | 171 |
| A025 play with cell phones | 169 |
| A045 smell | 165 |
| A047 apply cream to face | 166 |
| A062 cough | 168 |
| A063 sneeze | 168 |
| A064 yawn | 167 |
| A065 blow nose | 166 |
| A091 drink a toast | 112 |
| A144 wear a mask | 137 |
| A145 take off a mask | 135 |

Ще є (кількість за скелетами): A036 make a shh sign — 166, A037 touch the hair — 166, A013 put on glasses — 168, A067 headache — 165.

**Розмір людини в кадрі (мій вимір):** я взяла по 40 випадкових скелетів на клас (A125, A000, A001, A024, A064, A065), координати в пікселях кадру 1920×1080.

| Показник | Медіана | p10–p90 |
|---|---|---|
| Зріст людини | 307 px (≈28 % висоти кадру) | 162–506 px |
| Відстань між вухами | 31 px (≈1,6 % ширини кадру) | 17–53 px |
| Ширина плечей | ≈64 px | — |

- У вашому датасеті медіана голови — 26 % ширини кадру, тобто тут людина у 10–15 разів дрібніша.
- В усіх схожих класах розмір такий самий (зріст 284–294 px), тож модель не зможе відрізняти класи за масштабом.

**Як виглядають кадри (подивилася 3 кліпи A125):**
- площа перед будівлею, камера спереди й трохи згори;
- двір, вигляд згори під кутом приблизно 45°;
- коридор, камера під стелею.

Це дуже схоже на камери спостереження. Цигарку на 1080p не розрізнити: видно лише жест рук до рота або прикурювання. Чи палили справжні цигарки — UNVERIFIED. Для підходу через позу й поетапний аналіз жесту «рука до рота» це якраз реалістично.

**Формат:** AVI, кодек FMP4 (MPEG-4 Part 2). У заголовку контейнера 60 fps і 180–301 кадр (3–5 с). У файлах скелета кадрів приблизно вдвічі менше (143 проти 289), тож реальна частота кадрів — UNVERIFIED.

**Ліцензія (Terms на сайті):**
- лише некомерційні наукові дослідження;
- показувати кадри можна лише в академічних публікаціях і презентаціях (магістерська підходить);
- не можна поширювати;
- не можна створювати новий датасет без письмової згоди авторів.

**Як отримати:** пряма публічна тека Google Drive, без форми й без e-mail: https://drive.google.com/drive/folders/1QeYXeM_pbWBSSmpRr_rKHurMpI2TxAKs. Розміри я виміряла:

| Архів | Розмір |
|---|---|
| RGB, `all_rgb.zip.001–.010` (9×4,70 + 1,49 ГБ) | 43,76 ГБ |
| Night, `all_night.zip.001–.009` | 38,63 ГБ |
| `Skeleton.zip` | 0,66 ГБ |
| Fisheye, 9 частин | перша 4,4 ГБ, решту не міряла |

**Лише потрібні класи — так, перевірено.** Частини архіву — це звичайний zip, розрізаний 7-Zip на шматки. Google Drive підтримує HTTP Range-запити. Тому скрипт читає тільки каталог архіву і потрібні файли. Я так витягла 3 кліпи A125 і відкрила їх через OpenCV.

| Набір | RGB | Night |
|---|---|---|
| Лише smoke | 0,33 ГБ | 0,31 ГБ |
| Smoke + 13 схожих | **4,38 ГБ** | **3,94 ГБ** |
| Скелети A125 | <5 МБ | — |

Скрипт: `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/far_research/scripts/uav_human_fetch_classes.py`
- `--list` — лише показує розміри;
- `--classes 125,000,...` — вибір класів;
- `--night` — night-vision замість RGB;
- `--skeleton` — скелети.

Режим `--list` я протестувала. Можливі обмеження квот Google Drive — UNVERIFIED; скрипт повторює запит при збої.

**За тиждень з України:** так, можна почати сьогодні.

**Мінуси:**
- дії зіграні за сценарієм, кліпи короткі (3–5 с), здебільшого одна людина;
- MediaPipe на людині зростом приблизно 300 px, найімовірніше, треба запускати на вирізаній і збільшеній ділянці з людиною (порада, не перевірено);
- як альтернатива — використати готові COCO-17 скелети: точок зап'ястя, носа і плечей достатньо, щоб рахувати нормовану відстань «рука–рот».

**Розбиття:** cross-subject за ідентифікатором `Pxxx` (офіційні CSv1/CSv2).

---

## 2. AVA v2.2 — №2 (додаткові середньо-далекі складні приклади та тест)

**Що це:** Google. https://research.google.com/ava/
- Анотації: CC BY 4.0 (сторінка завантаження).
- Відео: дзеркало CVDF `https://s3.amazonaws.com/ava-dataset/trainval/<file>`, без форми.
- Клас **`smoke`, label_id 54**. Він також входить у 60-класний ActivityNet-піднабір.

**Мій розрахунок з `ava_train_v2.2.csv` + `ava_val_v2.2.csv`** (бокси на ключових кадрах з частотою 1 Гц, координати нормовані до ширини та висоти кадру):

| Клас | Боксів | Фільмів | Медіана W / H | W<20 % | W<10 % | W<20 % і H<50 % (треків) |
|---|---|---|---|---|---|---|
| **smoke** | 3 698 (1 031 трек) | 132 | 0,372 / 0,776 | **557 (15,1 %)** | **55 (1,5 %)** | **260 (7,0 %), 151 трек, 54 фільми** |
| drink | 2 856 | 197 | 0,343 / 0,749 | 611 (21,4 %) | 99 (3,5 %) | 390 (239) |
| eat | 4 100 | 176 | 0,345 / 0,699 | 865 (21,1 %) | 100 (2,4 %) | 721 (297) |
| answer phone | 4 392 | 121 | 0,533 / 0,861 | 317 (7,2 %) | 114 (2,6 %) | 198 (76) |
| text on/look at cellphone | 542 | 60 | 0,374 / 0,795 | 99 (18,3 %) | 47 (8,7 %) | 67 (34) |

- Квантилі ширини smoke: p10 0,173, p25 0,248, p50 0,372, p75 0,514.
- Висота бокса <30 % кадру лише у 2,4 % випадків.
- Окремо в smoke: W<20 % — 265 треків; W<10 % — 46 треків у 24 фільмах.

**Візуальна перевірка:** я витягла 2 ключові кадри прямо з S3 через OpenCV. «Малі» бокси паління виявилися фоновими персонажами у сценах фільмів. Кадри 854×480 і 640×480, з чорними смугами, тож така людина має приблизно 40–90 px заввишки.

Висновок: це медіум-далекі складні приклади з шумною розміткою, а не вигляд камери спостереження. Таблиця з 260 «далекими» боксами паління:
`/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/far_research/ava_smoke_far_boxes.csv`

**Фільми з найбільшою кількістю малих курців** (розміри файлів — із HEAD-запитів до CVDF):

| # | movie id | split | smoke боксів | W<20 % | W<10 % | W<20 % і H<50 % (треків) | файл | МБ |
|---|---|---|---|---|---|---|---|---|
| 1 | wEAeql4z1O0 | train | 49 | 41 | 3 | 29 (10) | .mp4 | 639 |
| 2 | 2KpThOF_QmE | train | 242 | 53 | 4 | 19 (6) | .mkv | 808 |
| 3 | o4xQ-BEa3Ss | val | 23 | 21 | 4 | 19 (12) | .mkv | 762 |
| 4 | xO4ABy2iOQA | train | 29 | 14 | 0 | 14 (8) | .mp4 | 314 |
| 5 | y7ncweROe9U | train | 42 | 14 | 0 | 12 (8) | .mkv | 520 |
| 6 | 4Y5qi1gD2Sw | train | 87 | 16 | 0 | 11 (2) | .mkv | 787 |
| 7 | UOfuzrwkclM | train | 63 | 11 | 5 | 10 (7) | .mkv | 446 |
| 8 | 1ReZIMmD_8E | train | 122 | 13 | 0 | 8 (6) | .mp4 | 494 |
| 9 | Vmef_8MY46w | train | 68 | 12 | 5 | 8 (5) | .mkv | 729 |
| 10 | b50s4AlOOKY | train | 26 | 15 | 3 | 7 (5) | .mkv | 427 |
| 11 | Db19rWN5BGo | train | 21 | 7 | 2 | 7 (4) | .mkv | 921 |
| 12 | Z1YV6wB037M | val | 17 | 14 | 3 | 6 (3) | .mkv | 300 |
| 13 | b5pRYl_djbs | train | 69 | 12 | 1 | 6 (4) | .mp4 | 522 |
| 14 | OGNnUvJq9RI | val | 29 | 8 | 1 | 6 (3) | .mkv | 508 |
| 15 | TCmNvNLRWrc | train | 45 | 7 | 0 | 6 (2) | .mkv | 756 |

Разом топ-15 повністю — 8,93 ГБ.

**Повні фільми качати не обов'язково.** Розмічене вікно — це 902–1798 с. S3 віддає `Accept-Ranges: bytes`, і OpenCV 4.13 на цьому Mac відкриває URL та перемотує до потрібної секунди (перевірено на t=1640 с і t=977 с). Як альтернатива: `ffmpeg -ss 900 -to 1800 -i <s3-url> -c copy out.mkv` — не тестувала, ffmpeg не встановлений.

**За тиждень:** так, сьогодні.

---

## 3. AVA-Kinetics v1.0 — паління лише великим планом, не підходить

- Анотації: https://storage.googleapis.com/deepmind-media/Datasets/ava_kinetics_v1_0.tar.gz (15,4 МБ), CC BY 4.0. Відео — Kinetics-700 з YouTube.
- smoke: 265 боксів у train (256 відео) і 115 у val (111 відео).
- Медіана W: 0,59 (train) і 0,68 (val).
- W<20 %: 26 (9,8 %) і 8 (7 %); W<10 %: 10 і 2.
- Схожі класи (train): drink 1 112 боксів, eat 1 740, answer phone 206.

---

## 4. HAA500 v1.1 — паління великим планом; корисно лише для фаз жесту

**Що це:** HKUST, Chung et al., ICCV 2021. https://www.cse.ust.hk/haa/

**Класи (перевірила за каталогом zip):**
- **`smoking_inhale` (20 кліпів), `smoking_exhale` (20)**;
- `using_inhaler` 20, `yawning` 20, `brushing_teeth` 20, `blowing_nose` 20;
- `drinking_with_cup` 20, `drinking_with_straw` 20;
- `eat_apple`, `eat_burger`, `eat_spagetti`, `eating_hotdogs`, `eating_ice_cream`, `eating_oyster` — по 20;
- `talking_on_phone` 20, `play_harmonica` 20, `whistle_one_hand` / `whistle_two_hands`, `blowing_gum`, `kiss`.
- Розбиття: 16 train / 1 val / 3 test на клас.

**Розмір людини:** **великий план.** Я переглянула всі 40 smoking-кліпів: це селфі-влоги з YouTube, обличчя займає значну частину кадру. 36 із 40 кліпів мають 1280×720 і 30 fps, медіана 53 кадри (≈1,8 с).

**Ліцензія:** файл LICENSE на сайті — MIT. Чи поширюється вона на YouTube-відео — UNVERIFIED.

**Як отримати:** Google Drive, `haa500_v1_1.zip` 4,10 ГБ. Окремі класи можна взяти через Range-запити: обидва smoking-класи — 17 МБ (перевірено).

**Навіщо:** мітки inhale / exhale для поетапного аналізу і клас inhaler як негатив. Далекого плану тут немає.

---

## 5. Moments in Time v2 — є smoking, але великий обсяг і розмір людини невідомий

**Що це:** MIT-IBM. http://moments.csail.mit.edu/

**Класи:** у `category_momentsv2.txt` (305 класів) є **`smoking`**, а також drinking, eating, chewing, licking, yawning, sneezing, coughing, telephoning, brushing, biting, spitting, whistling, blowing. Кліпи по 3 с.

**Не перевірено (UNVERIFIED):** кількість кліпів на клас і розмір людини в кадрі.

**Доступ:** Google-форма, треба вказати дані керівника як PI.
- Текст підтвердження у формі дає посилання на `Moments_in_Time_Raw_v2.zip` (275 ГБ).
- Умови: лише некомерційні дослідження й навчання, без поширення і публікації в соцмережах.
- Чи можна витягнути лише клас smoking — залежить від підтримки Range-запитів на їхньому сервері. Закритий URL я свідомо не перевіряла, тож це UNVERIFIED.

**За тиждень:** форма, схоже, відповідає автоматично, але без вибіркового завантаження обсяг набагато більший за бюджет.

---

## 6. ActivityNet 1.3 / HACS — мало прикладів, відео з YouTube частково зникли

Порахувала з `activity_net.v1-3.min.json`:

| Клас | train + val (екземплярів) | Відео | Годин |
|---|---|---|---|
| Smoking a cigarette | 81 + 47 | 70 | 1,2 |
| Smoking hookah | 63 + 31 | 61 | 0,8 |
| Drinking coffee | 67 + 39 | — | — |
| Drinking beer | 50 + 24 | — | — |
| Brushing teeth | 62 + 25 | — | — |

- Класу телефонної розмови немає.
- HACS має ті самі 200 класів (1,55 млн 2-секундних кліпів). Сайт hacs.csail.mit.edu сьогодні повернув 403.
- Відео треба качати з YouTube, частина видалена. Розмір людини — UNVERIFIED.
- Пріоритет низький.

---

## 7. Датасети без паління (лише як негативи або для тесту хибних тривог)

**MEVA** (Kitware/IARPA) — https://registry.opendata.aws/mevadata/
- Ліцензія **CC BY 4.0**, файл ліцензії: http://mevadata.org/resources/MEVA-data-license.txt
- S3 `s3://mevadata-public-01`, без реєстрації.
- 328 год, 516 ГБ, 4 259 кліпів, 29 справжніх камер спостереження, плюс 4,6 год з дрона.
- 37 активностей; паління немає. Є `person_talks_on_phone`, `person_texts_on_phone`, `person_reads_document`, `person_interacts_with_laptop`.
- Підходить як далекі негативи в реальному вигляді камер і для оцінки частоти хибних тривог. Можна вибрати лише кліпи з цими активностями за анотаціями. Розмір кліпу в середньому приблизно 121 МБ (це просто 516 ГБ / 4 259, окремо не міряла).

**Okutama-Action** — https://okutama-action.org/
- Ліцензія CC BY-NC-SA 3.0.
- 43 послідовності по хвилині, 4K, 30 fps, дрон на висоті 10–45 м, камера під кутом 45° або 90°.
- 12 класів: Reading, Handshaking, Drinking, Carrying підтверджені статтею; решта — UNVERIFIED. Паління немає.
- Dropbox: відео 14 + 4 ГБ, кадри 5,3 + 1,5 ГБ.
- Люди надто дрібні й часто зняті строго згори, тому не рекомендую.

**Інші — паління немає, для задачі не корисні:**
- **Drone-Action** (Perera 2019): 13 класів, 240 кліпів, FHD; повний список UNVERIFIED.
- **MOD20**: 20 спортивних та outdoor-класів.
- **FineGym**: лише гімнастика.
- **Charades**: перевірила `Charades_v1_classes.txt`, паління немає; є c106 drinking, c156 / c065 eating, c019 talking on phone, c153 sneezing — домашні негативи на середній відстані.
- **Ego4D / Ego-Exo4D**: зйомка від першої особи, класу паління немає (UNVERIFIED); для камер спостереження не підходять.

---

## Рейтинг і план у межах 30 ГБ

| # | Що взяти | ГБ | Роль |
|---|---|---|---|
| 1 | **UAV-Human RGB:** A125 + 13 схожих | **4,4** | основне навчання й тест на далекому плані (cross-subject) |
| 2 | UAV-Human night-vision, ті самі класи | 3,9 | стійкість до нічних і монохромних умов |
| 3 | AVA v2.2, топ-15 фільмів (smoke + drink / eat / answer phone) | ≤8,9 повністю, значно менше з перемотуванням до 902–1798 с | середньо-далекі складні приклади, додатковий тест |
| 4 | HAA500: smoking_inhale / exhale, using_inhaler, yawning, brushing_teeth, blowing_nose, drinking_*, talking_on_phone | ≈0,2 | розмітка фаз великим планом |
| 5 | MEVA: кліпи з `person_talks_on_phone` / `person_texts_on_phone` | на вибір, 2–5 | негативи з реальних камер, хибні тривоги |

Разом ≈17–22 ГБ. Не брати: AVA-Kinetics (великий план), MiT (275 ГБ без перевіреного вибіркового завантаження), ActivityNet / HACS (зникають з YouTube, мало прикладів), Okutama, Drone-Action, MOD20, FineGym, Charades, Ego (немає паління).

## Файли (у scratchpad/far_research)
- `scripts/uav_human_fetch_classes.py` — завантажувач лише потрібних класів UAV-Human (RGB, night, скелети)
- `ava_smoke_far_boxes.csv` — 260 далеких боксів паління в AVA
- `web/uav_skel_stats.json` — вимір розміру людини в UAV-Human
- `web/uav_rgb_index.json`, `web/uav_night_index.json` — список файлів і розмірів у zip
- `web/haa500_classes.txt` — 500 класів HAA500
- приклади кадрів:
  - `uav_sample/*_mid.jpg`, `uav_sample/p2_mid.jpg`, `uav_sample/crop_seq.jpg`
  - `ava_frames/*.jpg`
  - `haa_sample/contact.jpg`

## Джерела
- [UAV-Human, сайт](https://sutdcv.github.io/uav-human-web/) · [GitHub](https://github.com/sutdcv/UAV-Human) · [стаття](https://arxiv.org/abs/2104.00946) · [Google Drive](https://drive.google.com/drive/folders/1QeYXeM_pbWBSSmpRr_rKHurMpI2TxAKs)
- [AVA, завантаження](https://sites.research.google/gr/ava/download/) · [дзеркало CVDF](https://github.com/cvdfoundation/ava-dataset) · [анотації AVA-Kinetics](https://storage.googleapis.com/deepmind-media/Datasets/ava_kinetics_v1_0.tar.gz)
- [HAA500](https://www.cse.ust.hk/haa/)
- [Moments in Time](http://moments.csail.mit.edu/) · [список класів](https://raw.githubusercontent.com/zhoubolei/moments_models/v2/category_momentsv2.txt)
- [ActivityNet 1.3 json](https://raw.githubusercontent.com/activitynet/ActivityNet/master/Evaluation/data/activity_net.v1-3.min.json) · [стаття HACS](https://arxiv.org/abs/1712.09374)
- [MEVA на AWS](https://registry.opendata.aws/mevadata/) · [визначення анотацій MEVA](https://gitlab.kitware.com/meva/meva-data-repo/-/raw/40f68e52b0affbdceb31f0f61417433863ffdc8b/documents/MEVA-Annotation-Definitions.pdf)
- [Okutama-Action](https://okutama-action.org/) · [стаття](https://arxiv.org/abs/1706.03038)
- [Drone-Action](https://www.mdpi.com/2504-446x/3/4/82) · [MOD20](https://arxiv.org/abs/2110.04119)
- [Charades](https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades.zip)