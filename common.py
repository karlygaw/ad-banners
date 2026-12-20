"""common.py — общий код для ноутбуков 01 (данные + OCR), 02 (обучение), 03 (оценка).

Что внутри:
  1. OCR (EasyOCR ru+en и Tesseract kaz+rus+eng) с кэшем в metadata/*.csv
  2. Словарь ключевых слов (kk/ru/en) -> класс рекламы (для авторазметки и простого baseline)
  3. Датасет и модель: картинка (ViT-S) + текст OCR (XLM-R / Kaz-RoBERTa) + modality dropout
  4. CLIP-probe: замороженный CLIP + логистическая регрессия
  5. Обучение одного запуска и предсказание по сохранённому запуску
"""
import os, re, json, random, time, glob
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
RUNS = "runs_v2"          # новые запуски (старые лежат в runs/)
RES = "results_v2"        # новые результаты (старые лежат в results/)
OCR_CSV = "metadata/ocr.csv"
IMG = 224


# ───────────────────────── 1. OCR ─────────────────────────
def clean_text(s):
    """Нижний регистр, только буквы/цифры/%/дефис, без одиночных символов и повторов слов."""
    s = str(s or "").lower()
    s = re.sub(r"[^\w%\-]+", " ", s, flags=re.UNICODE)
    seen, out = set(), []
    for t in s.split():
        t = t.strip("-_")
        if len(t) < 2 or len(set(t)) == 1:
            continue
        if sum(ch.isalnum() for ch in t) < 2:
            continue
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
    return " ".join(out)


def _open_for_ocr(path, max_side=1600):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    return img


def _tess_job(path):
    """Один файл через Tesseract (kaz+rus+eng). Верхний уровень модуля, чтобы работал multiprocessing."""
    import pytesseract
    try:
        have = set(pytesseract.get_languages())
        lang = "+".join(l for l in ("kaz", "rus", "eng") if l in have) or "eng"
        img = _open_for_ocr(path)
        gray = ImageOps.autocontrast(ImageOps.grayscale(img))
        cfg = "--oem 1 --psm 11"
        text = pytesseract.image_to_string(gray, lang=lang, config=cfg)
        if len(clean_text(text).split()) < 3:       # белый текст на тёмном фоне
            text += " " + pytesseract.image_to_string(ImageOps.invert(gray), lang=lang, config=cfg)
        return path, text
    except Exception as e:                           # битый файл не должен ронять весь прогон
        return path, ""


def _read_cache(csv_path):
    if os.path.exists(csv_path):
        d = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        return dict(zip(d["path"], d["text"]))
    return {}


def _write_cache(csv_path, cache):
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    pd.DataFrame({"path": list(cache), "text": list(cache.values())}).to_csv(csv_path, index=False)


def ocr_pass(paths, engine, save_every=50):
    """Один движок по списку файлов. Результат кэшируется в metadata/ocr_<engine>.csv, прогон можно продолжать."""
    csv_path = f"metadata/ocr_{engine}.csv"
    cache = _read_cache(csv_path)
    todo = [p for p in dict.fromkeys(paths) if p not in cache]
    print(f"[{engine}] уже есть {len(cache)}, осталось {len(todo)}")
    if not todo:
        return cache
    t0 = time.time()
    if engine == "easyocr":
        import easyocr, torch
        reader = easyocr.Reader(["ru", "en"], gpu=torch.cuda.is_available(), verbose=False)
        for i, p in enumerate(todo, 1):
            try:
                arr = np.array(_open_for_ocr(p))
                res = reader.readtext(arr, detail=1, paragraph=False)
                cache[p] = " ".join(t for _, t, conf in res if conf >= 0.25)
            except Exception:
                cache[p] = ""
            if i % save_every == 0 or i == len(todo):
                _write_cache(csv_path, cache)
                print(f"  {i}/{len(todo)}  {(time.time() - t0) / 60:.1f} мин")
    elif engine == "tesseract":
        from concurrent.futures import ProcessPoolExecutor
        workers = max(1, os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, (p, text) in enumerate(ex.map(_tess_job, todo, chunksize=4), 1):
                cache[p] = text
                if i % save_every == 0 or i == len(todo):
                    _write_cache(csv_path, cache)
                    print(f"  {i}/{len(todo)}  {(time.time() - t0) / 60:.1f} мин")
    else:
        raise ValueError(engine)
    return cache


def build_ocr_table(paths, engines=("easyocr", "tesseract")):
    """Запускает нужные движки, склеивает результат и обновляет metadata/ocr.csv (path, text)."""
    parts = []
    for e in engines:
        try:
            parts.append(ocr_pass(paths, e))
        except Exception as ex:
            print(f"!! движок {e} не сработал: {type(ex).__name__}: {ex}")
    table = _read_cache(OCR_CSV)
    for p in dict.fromkeys(paths):
        raw = " ".join(c.get(p, "") for c in parts)
        table[p] = clean_text(raw)
    _write_cache(OCR_CSV, table)
    return table


def alias_ocr(mapping):
    """mapping: {новый_путь: старый_путь}. Копирует уже готовый OCR из старого пути в новый (не гоняем OCR дважды)."""
    for e in ("easyocr", "tesseract"):
        f = f"metadata/ocr_{e}.csv"
        c = _read_cache(f)
        changed = False
        for dst, src in mapping.items():
            if src in c and dst not in c:
                c[dst] = c[src]
                changed = True
        if changed:
            _write_cache(f, c)


def load_ocr():
    return _read_cache(OCR_CSV)


def ocr_single(img, engines=("easyocr", "tesseract"), _cache={}):
    """OCR для одной PIL-картинки (для демо)."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        img.convert("RGB").save(f.name, quality=92)
        path = f.name
    texts = []
    if "easyocr" in engines:
        try:
            import easyocr, torch
            if "reader" not in _cache:
                _cache["reader"] = easyocr.Reader(["ru", "en"], gpu=torch.cuda.is_available(), verbose=False)
            res = _cache["reader"].readtext(np.array(_open_for_ocr(path)), detail=1, paragraph=False)
            texts.append(" ".join(t for _, t, conf in res if conf >= 0.25))
        except Exception as e:
            print("easyocr:", e)
    if "tesseract" in engines:
        texts.append(_tess_job(path)[1])
    return clean_text(" ".join(texts))


# ─────────────────── 2. Ключевые слова (kk / ru / en) ───────────────────
KEYWORDS = {
    "finance": [r"банк", r"кредит", r"рассрочк", r"займ", r"микрокред", r"депозит", r"ипотек", r"ломбард",
                r"залог", r"kaspi", r"каспи", r"halyk", r"халык", r"jusan", r"жусан", r"forte", r"\bbcc\b",
                r"home\s?credit", r"freedom", r"фридом", r"инвест", r"страхов", r"сақтандыр", r"несие",
                r"бөліп", r"аманат", r"пайыз", r"процент", r"обмен валют", r"қарыз", r"кепіл", r"скупк"],
    "food_drink": [r"кафе", r"ресторан", r"пицц", r"pizza", r"бургер", r"burger", r"суши", r"sushi", r"ролл",
                   r"кофе", r"coffee", r"\bчай\b", r"шашлык", r"плов", r"самса", r"бешбармак", r"донер",
                   r"doner", r"шаурм", r"фастфуд", r"fast\s?food", r"меню", r"напит", r"\bсок\b", r"лимонад",
                   r"пиво", r"шоколад", r"мороженое", r"хлеб", r"\bнан\b", r"тағам", r"тамақ", r"асхана",
                   r"дәмхана", r"кондитер", r"\bторт", r"выпечк", r"продукт", r"супермаркет", r"гипермаркет",
                   r"magnum", r"магнум", r"galmart", r"гал\s?март", r"arbuz", r"азық", r"\bkfc\b", r"mcdonald",
                   r"макдоналдс", r"starbucks", r"dodo", r"додо", r"coca", r"pepsi", r"fanta", r"bahandi",
                   r"баханди", r"вкусн", r"дәмді", r"қымыз", r"доставка еды"],
    "retail": [r"скидк", r"\bакци[яи]", r"распродаж", r"\bsale\b", r"магазин", r"дүкен", r"жеңілдік", r"арзандат",
               r"сатылым", r"одежд", r"киім", r"обув", r"аяқ\s?киім", r"куртк", r"электроник", r"смартфон",
               r"iphone", r"samsung", r"xiaomi", r"sulpak", r"технодом", r"technodom", r"mechta", r"мечта",
               r"\bshop\b", r"outlet", r"\bмолл\b", r"\bmall\b", r"коллекц", r"мебел", r"жиһаз", r"ozon",
               r"wildberries", r"aliexpress", r"temu", r"интернет-?магазин", r"маркетплейс", r"новинк",
               r"бутик", r"ювелир", r"сатып ал", r"выгод", r"тиімді", r"секонд", r"хозтовар", r"бытов\w+ техник"],
    "restricted": [r"букмекер", r"казино", r"casino", r"лотере", r"\bлото\b", r"тотализатор", r"джекпот", r"jackpot",
                   r"ставки на", r"ставка на", r"1xbet", r"1хбет", r"melbet", r"мелбет", r"fonbet", r"фонбет",
                   r"winline", r"betboom", r"parimatch", r"olimp", r"олимп\s?бет", r"\bbet\b", r"bet365",
                   r"betting", r"сигарет", r"табак", r"темекі", r"шылым", r"вейп", r"vape", r"кальян",
                   r"iqos", r"\bглo\b", r"\bglo\b", r"никотин", r"нікотин", r"стик\w* для"],
    "other_ads": [r"клиник", r"стоматолог", r"медицин", r"\bврач", r"емхана", r"дәрігер", r"аптек", r"дәріхана",
                  r"анализ", r"\bузи\b", r"ремонт", r"\bокн[аоы]\b", r"\bдвер", r"потолк", r"\bкурс",
                  r"обучени", r"\bшкол", r"университет", r"колледж", r"білім", r"\bоқу\b", r"репетитор",
                  r"недвижим", r"квартир", r"новостройк", r"\bжк\b", r"тұрғын", r"пәтер", r"концерт", r"билет",
                  r"фестиваль", r"театр", r"\bкино\b", r"\bцирк", r"такси", r"yandex", r"яндекс", r"indrive",
                  r"beeline", r"билайн", r"kcell", r"tele2", r"altel", r"\bactiv\b", r"тариф", r"байланыс",
                  r"\bаким", r"әкімдік", r"мемлекет", r"құттықтай", r"поздравл", r"наурыз",
                  r"день независимост", r"тәуелсіздік", r"победы", r"жеңіс", r"волонтер", r"қайырымдылық",
                  r"благотвор", r"мечеть", r"намаз", r"красот", r"сұлулық", r"барбершоп", r"косметолог",
                  r"фитнес", r"массаж", r"юрист", r"адвокат", r"нотариус", r"отель", r"клининг",
                  r"грузоперевоз", r"реклам", r"жарнама", r"туризм", r"\bтур\b"],
    "no_ad": [r"көшесі", r"\bулица", r"\bул\.", r"проспект", r"даңғыл", r"остановк", r"аялдама", r"парковк",
              r"тұрақ", r"\bвход\b", r"\bвыход\b", r"кіреберіс", r"\bшығу\b", r"осторожно",
              r"назар аударыңыз", r"\bстоп\b", r"запрещ", r"тыйым", r"пешеход", r"жаяу", r"эвакуац",
              r"поворот", r"налево", r"направо"],
}
_KW_RE = {c: [re.compile(p, re.I) for p in pats] for c, pats in KEYWORDS.items()}


def kw_counts(text, classes):
    """Сколько РАЗНЫХ шаблонов каждого класса нашлось в тексте (вектор по порядку classes)."""
    text = str(text or "").lower()
    return np.array([sum(bool(p.search(text)) for p in _KW_RE.get(c, [])) for c in classes], dtype=float)


def kw_label(text, classes, min_hits=2, margin=1):
    """Класс по ключевым словам или None, если уверенности нет."""
    v = kw_counts(text, classes)
    order = np.argsort(-v)
    top, second = v[order[0]], v[order[1]] if len(v) > 1 else 0
    if top >= min_hits and top - second >= margin:
        return classes[int(order[0])], int(top)
    return None, int(top)


# ─────────────────── 3. Данные и модель ───────────────────
def _torch():
    import torch
    return torch


def get_transforms():
    from torchvision import transforms as T
    NORM = T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    PLAIN = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), NORM])
    PHONE = T.Compose([   # имитация фото с телефона: ракурс, свет, размытие, перекрытия
        T.RandomResizedCrop(IMG, scale=(0.5, 1.0), ratio=(0.75, 1.33)),
        T.RandomPerspective(0.25, p=0.4), T.RandomRotation(8),
        T.ColorJitter(0.35, 0.35, 0.3, 0.03), T.RandomGrayscale(0.1),
        T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.3),
        T.ToTensor(), NORM, T.RandomErasing(p=0.2, scale=(0.02, 0.1))])
    return PLAIN, PHONE


def make_dataset_class():
    import torch
    from torch.utils.data import Dataset

    class MMDataset(Dataset):
        """Картинка + текст OCR + метка. use_img/use_text выключают ненужную ветку (экономит время)."""
        def __init__(self, paths, targets, texts, transform, tok=None, max_len=96,
                     train=False, use_img=True, use_text=True, tok_drop=0.15):
            self.paths, self.targets, self.texts = list(paths), list(targets), list(texts)
            self.transform, self.tok, self.max_len = transform, tok, max_len
            self.train, self.use_img, self.use_text, self.tok_drop = train, use_img, use_text, tok_drop

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            if self.use_img:
                x = self.transform(Image.open(self.paths[i]).convert("RGB"))
            else:
                x = torch.zeros(3, 1, 1)
            if self.use_text:
                t = self.texts[i] or ""
                if self.train and self.tok_drop > 0:          # случайно выбрасываем слова OCR
                    t = " ".join(w for w in t.split() if random.random() >= self.tok_drop)
                enc = self.tok(t, truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt")
                ids, mask = enc["input_ids"][0], enc["attention_mask"][0]
            else:
                ids, mask = torch.zeros(1, dtype=torch.long), torch.ones(1, dtype=torch.long)
            return x, ids, mask, self.targets[i]

    return MMDataset


def make_model_class():
    import torch
    import torch.nn as nn

    class FusionNet(nn.Module):
        """ViT-S по картинке и/или трансформер по тексту OCR; признаки склеиваются и идут в MLP-голову.
        modality dropout: при обучении у части примеров обнуляем картинку или текст,
        чтобы модель не опиралась только на фон/стиль картинки."""
        def __init__(self, n_classes, img_name=None, txt_name=None, pretrained=True,
                     drop=0.3, p_moddrop=0.25, drop_path=0.1):
            super().__init__()
            import timm
            from transformers import AutoModel, AutoConfig
            self.img = timm.create_model(img_name, pretrained=pretrained, num_classes=0,
                                         drop_path_rate=drop_path) if img_name else None
            if txt_name:
                self.txt = (AutoModel.from_pretrained(txt_name) if pretrained
                            else AutoModel.from_config(AutoConfig.from_pretrained(txt_name)))
            else:
                self.txt = None
            d = (self.img.num_features if self.img is not None else 0) + \
                (self.txt.config.hidden_size if self.txt is not None else 0)
            self.p_moddrop = p_moddrop
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, 256), nn.GELU(),
                                      nn.Dropout(drop), nn.Linear(256, n_classes))

        def forward(self, x, ids=None, mask=None):
            feats = []
            fi = ft = None
            if self.img is not None:
                fi = self.img(x)
            if self.txt is not None:
                h = self.txt(input_ids=ids, attention_mask=mask).last_hidden_state
                m = mask.unsqueeze(-1).to(h.dtype)
                ft = (h * m).sum(1) / m.sum(1).clamp(min=1)          # среднее по токенам
            if fi is not None and ft is not None and self.training and self.p_moddrop > 0:
                r = torch.rand(fi.size(0), device=fi.device)
                keep_i = (r >= self.p_moddrop / 2).unsqueeze(1).to(fi.dtype)
                keep_t = ((r < self.p_moddrop / 2) | (r >= self.p_moddrop)).unsqueeze(1).to(ft.dtype)
                fi, ft = fi * keep_i, ft * keep_t
            if fi is not None:
                feats.append(fi.float())
            if ft is not None:
                feats.append(ft.float())
            return self.head(torch.cat(feats, 1))

    return FusionNet


# ─────────────────── 4. CLIP-probe ───────────────────
def _unwrap_feats(out):
    import torch
    if torch.is_tensor(out):
        return out
    for attr in ("image_embeds", "pooler_output"):
        if getattr(out, attr, None) is not None:
            return getattr(out, attr)
    return out[0]


def clip_features(paths, model_name="openai/clip-vit-base-patch32", bs=64):
    """Эмбеддинги CLIP, кэш в metadata/clip_feats.npz (ключ = путь + модель)."""
    import torch
    from transformers import CLIPModel, CLIPProcessor
    cache_file = "metadata/clip_feats.npz"
    key = lambda p: f"{model_name}|{p}"
    cache = {}
    if os.path.exists(cache_file):
        z = np.load(cache_file, allow_pickle=True)
        cache = dict(zip(z["keys"].tolist(), z["feats"]))
    todo = [p for p in dict.fromkeys(paths) if key(p) not in cache]
    if todo:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = CLIPModel.from_pretrained(model_name).to(dev).eval()
        proc = CLIPProcessor.from_pretrained(model_name)
        for i in range(0, len(todo), bs):
            batch = todo[i:i + bs]
            imgs = [Image.open(p).convert("RGB") for p in batch]
            with torch.no_grad():
                pv = proc(images=imgs, return_tensors="pt")["pixel_values"].to(dev)
                f = _unwrap_feats(model.get_image_features(pixel_values=pv)).float()
                f = torch.nn.functional.normalize(f, dim=-1).cpu().numpy()
            for p, v in zip(batch, f):
                cache[key(p)] = v
        os.makedirs("metadata", exist_ok=True)
        np.savez(cache_file, keys=np.array(list(cache)), feats=np.stack(list(cache.values())))
    return np.stack([cache[key(p)] for p in paths])


# ─────────────────── 5. Конфиги, обучение, предсказание ───────────────────
def cfg(kind="fusion", img=None, txt=None, lr_img=5e-5, lr_txt=2e-5, lr_head=5e-4, epochs=12, ls=0.1,
        moddrop=0.25, tok_drop=0.15, wd=0.05, seeds=(1, 2, 3), bs=32, patience=5, aug="phone", clip="openai/clip-vit-base-patch32"):
    return dict(kind=kind, img=img, txt=txt, lr_img=lr_img, lr_txt=lr_txt, lr_head=lr_head, epochs=epochs,
                ls=ls, moddrop=moddrop, tok_drop=tok_drop, wd=wd, seeds=list(seeds), bs=bs,
                patience=patience, aug=aug, clip=clip)


def set_seed(seed):
    import torch
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def macro_f1_np(y, p, k):
    tp = np.bincount(y[y == p], minlength=k)
    total = np.bincount(y, minlength=k) + np.bincount(p, minlength=k)
    return float((2 * tp[total > 0] / total[total > 0]).mean())


def train_one(name, c, seed, split, classes, ocr, debug=False):
    """Обучает один запуск и сохраняет runs_v2/<name>_s<seed>/{best.pt|lr.joblib, done.json, history.csv}."""
    import torch, torch.nn as nn
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
    import pandas as pd
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = f"{RUNS}/{'debug_' if debug else ''}{name}_s{seed}"
    if os.path.exists(f"{run_dir}/done.json") and not debug:
        print("уже обучена:", run_dir)
        return None
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    set_seed(seed)
    to_idx = {k: i for i, k in enumerate(classes)}
    tr, va = split[split["split"] == "train"], split[split["split"] == "val"]
    tr_y, va_y = np.array([to_idx[x] for x in tr["label"]]), np.array([to_idx[x] for x in va["label"]])
    start = time.time()

    # ---- CLIP-probe: замороженный CLIP + логистическая регрессия ----
    if c["kind"] == "clip_probe":
        import joblib
        from sklearn.linear_model import LogisticRegression
        Xtr, Xva = clip_features(tr["path"].tolist(), c["clip"]), clip_features(va["path"].tolist(), c["clip"])
        best = (-1, None, None)
        for C in [0.3, 1, 3, 10, 30]:
            lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xtr, tr_y)
            f1 = macro_f1_np(va_y, lr.predict(Xva), len(classes))
            print(f"{name} C={C}: val_f1={f1:.3f}")
            if f1 > best[0]:
                best = (f1, C, lr)
        joblib.dump(best[2], f"{run_dir}/lr.joblib")
        json.dump(dict(kind="clip_probe", clip=c["clip"], classes=classes, C=best[1], val_f1=best[0]),
                  open(f"{run_dir}/done.json", "w"))
        best_f1, best_epoch, epochs = best[0], 0, 0
    else:
        # ---- нейросеть: картинка и/или текст ----
        MMDataset, FusionNet = make_dataset_class(), make_model_class()
        PLAIN, PHONE = get_transforms()
        use_img, use_text = bool(c["img"]), bool(c["txt"])
        tok = AutoTokenizer.from_pretrained(c["txt"]) if use_text else None
        txt_of = lambda d: [ocr.get(p, "") for p in d["path"]]
        freq = np.bincount(tr_y, minlength=len(classes))
        sampler = WeightedRandomSampler([1.0 / freq[y] for y in tr_y], num_samples=len(tr_y), replacement=True)
        tf_train = PHONE if c["aug"] == "phone" else PLAIN
        kw = dict(tok=tok, use_img=use_img, use_text=use_text)
        train_dl = DataLoader(MMDataset(tr["path"], tr_y, txt_of(tr), tf_train, train=True, tok_drop=c["tok_drop"], **kw),
                              c["bs"], sampler=sampler, num_workers=2, drop_last=True)
        val_dl = DataLoader(MMDataset(va["path"], va_y, txt_of(va), PLAIN, **kw), 64, shuffle=False, num_workers=2)

        model = FusionNet(len(classes), c["img"], c["txt"], pretrained=True, p_moddrop=c["moddrop"]).to(device)
        groups = [dict(params=list(model.head.parameters()), lr=c["lr_head"])]
        if model.img is not None:
            groups.append(dict(params=list(model.img.parameters()), lr=c["lr_img"]))
        if model.txt is not None:
            groups.append(dict(params=list(model.txt.parameters()), lr=c["lr_txt"]))
        opt = torch.optim.AdamW(groups, weight_decay=c["wd"])
        epochs = 1 if debug else c["epochs"]
        total_steps = max(1, epochs * len(train_dl))
        sched = get_cosine_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=c["ls"])
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        limit = 2 if debug else None

        def run_epoch(loader, training):
            model.train(training)
            tot, n, preds, labels = 0.0, 0, [], []
            for i, (x, ids, mask, y) in enumerate(loader):
                if limit is not None and i >= limit:
                    break
                x, ids, mask, y = x.to(device), ids.to(device), mask.to(device), y.to(device)
                with torch.set_grad_enabled(training):
                    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                        logits = model(x, ids if use_text else None, mask if use_text else None)
                        loss = loss_fn(logits.float(), y)
                if training:
                    opt.zero_grad()
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update(); sched.step()
                tot += loss.item() * len(y); n += len(y)
                preds += logits.argmax(1).cpu().tolist(); labels += y.cpu().tolist()
            return tot / max(n, 1), macro_f1_np(np.array(labels), np.array(preds), len(classes))

        best_f1, best_loss, best_epoch, bad, history = -1.0, 9e9, 0, 0, []
        for ep in range(1, epochs + 1):
            tl, tf1 = run_epoch(train_dl, True)
            vl, vf1 = run_epoch(val_dl, False)
            history.append(dict(epoch=ep, train_loss=tl, train_f1=tf1, val_loss=vl, val_f1=vf1))
            print(f"{name} s{seed} {ep}/{epochs}: train_loss={tl:.3f} val_loss={vl:.3f} train_f1={tf1:.3f} val_f1={vf1:.3f}")
            if vf1 > best_f1 or (vf1 == best_f1 and vl < best_loss):
                best_f1, best_loss, best_epoch, bad = vf1, vl, ep, 0
                torch.save(model.state_dict(), f"{run_dir}/best.pt")
            else:
                bad += 1
                if bad >= c["patience"] and not debug:
                    print("ранняя остановка")
                    break
        pd.DataFrame(history).to_csv(f"{run_dir}/history.csv", index=False)
        json.dump(dict(kind="fusion", img=c["img"], txt=c["txt"], classes=classes, best_epoch=best_epoch,
                       val_f1=best_f1), open(f"{run_dir}/done.json", "w"))

    row = dict(exp=name, seed=seed, debug=int(debug), kind=c["kind"], img=c["img"], txt=c["txt"],
               lr_img=c["lr_img"], lr_txt=c["lr_txt"], moddrop=c["moddrop"], ls=c["ls"], epochs=epochs,
               best_epoch=best_epoch, val_macro_f1=round(best_f1, 4),
               minutes=round((time.time() - start) / 60, 2), date=time.strftime("%Y-%m-%d %H:%M"))
    log = f"{RES}/experiment_log.csv"
    pd.DataFrame([row]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
    return best_f1


_PRED_CACHE = {}


def predict(run_dir, classes, paths, texts, bs=64):
    """Логиты сохранённого запуска (numpy, форма [n, число классов])."""
    import torch
    from torch.utils.data import DataLoader
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info = json.load(open(f"{run_dir}/done.json"))
    assert info["classes"] == list(classes), "классы изменились после обучения"
    if info["kind"] == "clip_probe":
        import joblib
        lr = joblib.load(f"{run_dir}/lr.joblib")
        return lr.decision_function(clip_features(list(paths), info["clip"]))
    from transformers import AutoTokenizer
    MMDataset, FusionNet = make_dataset_class(), make_model_class()
    PLAIN, _ = get_transforms()
    use_img, use_text = bool(info["img"]), bool(info["txt"])
    model = FusionNet(len(classes), info["img"], info["txt"], pretrained=False)
    model.load_state_dict(torch.load(f"{run_dir}/best.pt", map_location="cpu"))
    model = model.to(device).eval()
    tok = AutoTokenizer.from_pretrained(info["txt"]) if use_text else None
    ds = MMDataset(paths, [0] * len(paths), texts, PLAIN, tok=tok, use_img=use_img, use_text=use_text)
    out = []
    with torch.no_grad():
        for x, ids, mask, _ in DataLoader(ds, bs, shuffle=False, num_workers=2):
            out.append(model(x.to(device), ids.to(device) if use_text else None,
                             mask.to(device) if use_text else None).float().cpu())
    return torch.cat(out).numpy()


def vit_gradcam(model, x, target=None):
    """Grad-CAM для ViT (ветка картинки модели FusionNet без текста). x: тензор [1,3,H,W]. Возвращает карту [H,W] в 0..1."""
    import torch
    import torch.nn.functional as F
    store = {}
    layer = model.img.blocks[-1].norm1
    handle = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    model.eval()
    try:
        with torch.enable_grad():
            out = model(x)
            if target is None:
                target = int(out[0].argmax())
            a = store["a"]
            g = torch.autograd.grad(out[0, target], a)[0][0]        # [токены, D]
    finally:
        handle.remove()
    a0 = a[0].detach()
    w = g[1:].mean(0)                                                # вес каждого канала
    cam = torch.relu((a0[1:] * w).sum(-1))                          # по патчам (без CLS)
    n = int(round(cam.numel() ** 0.5))
    cam = F.interpolate(cam.reshape(1, 1, n, n), size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.cpu().numpy()
