"""Generate deterministic English and French document-linkage examples."""

import argparse
import hashlib
import json
import random
from itertools import product
from pathlib import Path
from typing import NamedTuple

SYSTEM_PROMPT = (
    "Link the requested invoice to its source records. Follow the user's document matching and JSON instructions."
)
TRAIN_LAYOUTS = ("cards", "register")
EVAL_LAYOUTS = ("grid", "dispatch")
LANGUAGES = ("en", "fr")
RECEIPT_STATES = ("missing", "zero", "positive")
TEXT = {
    "en": {
        "task": "Extract the records for invoice {key}. Match its purchase-order reference and item code in both the order and the receipt. Use null for receipt if none matches both, even if other receipts appear. A matching zero-unit receipt is present.",
        "format": "Return one JSON object with keys invoice, order, and receipt. The invoice and order each contain id, quantity, and unit_cents. The receipt is null or an object with id and quantity. Copy IDs exactly and use integers. All amounts are in cents.",
        "invoice": "Invoice",
        "order": "Purchase order",
        "receipt": "Goods receipt",
        "id": "Document ID",
        "po": "Purchase-order reference",
        "item": "Item code",
        "quantity": "Units",
        "price": "Cents per unit",
        "kind": "Type",
        "supplier": "Supplier for all documents",
        "dispatch": "The {kind} {key} reports {quantity} units for item {item} under order reference {po}.",
        "dispatch_price": "Its unit price is {price} cents.",
    },
    "fr": {
        "task": "Extrayez les documents liés à la facture {key}. Le bon de commande et le bon de réception doivent correspondre à la référence de commande et au code article de cette facture. Utilisez null pour receipt si aucun bon ne correspond aux deux. Un bon correspondant de zéro unité reste présent.",
        "format": "Renvoyez un objet JSON avec les clés invoice, order et receipt. Les objets invoice et order contiennent id, quantity et unit_cents. La clé receipt vaut null ou contient id et quantity. Recopiez les identifiants à l'identique et utilisez des entiers. Tous les montants sont en centimes.",
        "invoice": "Facture",
        "order": "Bon de commande",
        "receipt": "Bon de réception",
        "id": "Identifiant",
        "po": "Référence de commande",
        "item": "Code article",
        "quantity": "Unités",
        "price": "Centimes par unité",
        "kind": "Type",
        "supplier": "Fournisseur commun à tous les documents",
        "dispatch": "Document {kind} {key}. Pour la commande {po}, l'article {item} est enregistré pour {quantity} unités.",
        "dispatch_price": "Le prix unitaire indiqué est de {price} centimes.",
    },
}


class Document(NamedTuple):
    kind: str
    key: str
    po: str
    item: str
    quantity: int
    unit_cents: int | None = None


def json_text(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(json_text(value).encode("utf-8")).hexdigest()


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(f"{json_text(row)}\n")


def render(layout, language, invoice, supplier, documents, rng):
    text = TEXT[language]
    documents = list(documents)
    rng.shuffle(documents)
    lines = []
    if layout == "grid":
        lines.append(" | ".join(text[key] for key in ("quantity", "id", "price", "item", "kind", "po")))
    for kind, key, po, item, quantity, price in documents:
        name = text[kind]
        if layout == "cards":
            card = f"[{name} {key}]\n{text['po']}: {po}\n{text['item']}: {item}\n{text['quantity']}: {quantity}"
            if price is not None:
                card += f"\n{text['price']}: {price}"
            lines.append(card)
        elif layout == "register":
            amount = f"; {text['price']}={price}" if price is not None else ""
            lines.append(
                f"- {key}; {name}; {text['item']}={item}; {text['quantity']}={quantity}; {text['po']}={po}{amount}"
            )
        elif layout == "grid":
            lines.append(f"{quantity} | {key} | {price if price is not None else '-'} | {item} | {name} | {po}")
        elif layout == "dispatch":
            line = text["dispatch"].format(kind=name.lower(), key=key, po=po, item=item, quantity=quantity)
            if price is not None:
                line += " " + text["dispatch_price"].format(price=price)
            lines.append(line)
        else:
            raise ValueError(f"Unknown layout {layout}")
    separator = " " if layout == "dispatch" else "\n\n" if layout == "cards" else "\n"
    return "\n".join(
        (
            text["task"].format(key=invoice.key),
            text["format"],
            "",
            f"{text['supplier']}: {supplier}",
            separator.join(lines),
        )
    )


def make_case(rng, layout, language, state):
    stem = f"{rng.getrandbits(32):08X}"
    suffixes = rng.sample("ABCDEFGH", 2)
    po, distractor_po = (f"PO-{stem}-{suffix}" for suffix in suffixes)
    item, other_item = (f"SKU-{n}" for n in rng.sample(range(1000, 10000), 2))
    order_price = rng.randint(150, 25000)
    order = Document("order", po, po, item, rng.randint(8, 128), order_price)
    invoice_id, peer_invoice_id = (f"IN-{n:010X}" for n in rng.sample(range(2**40), 2))
    invoice = Document("invoice", invoice_id, po, item, rng.randint(1, 120), order_price + rng.randint(-40, 40))
    peer_order = Document("order", distractor_po, distractor_po, item, rng.randint(1, 160), rng.randint(150, 25000))
    peer_invoice = Document(
        "invoice", peer_invoice_id, distractor_po, item, rng.randint(1, 120), rng.randint(150, 25000)
    )
    receipt_codes = rng.sample([f"RC-{stem}-{n}" for n in "ABCDEFGH"], 3)
    peer_receipt = Document("receipt", receipt_codes[0], distractor_po, item, rng.randint(1, 120))
    other_item_receipt = Document("receipt", receipt_codes[1], po, other_item, rng.randint(1, 120))
    matching_receipt = (
        None
        if state == "missing"
        else Document("receipt", receipt_codes[2], po, item, 0 if state == "zero" else rng.randint(1, 120))
    )
    documents = [invoice, order, peer_invoice, peer_order, peer_receipt, other_item_receipt]
    if matching_receipt is not None:
        documents.append(matching_receipt)

    def typed(record):
        result = {"id": record.key, "quantity": record.quantity}
        if record.unit_cents is not None:
            result["unit_cents"] = record.unit_cents
        return result

    # Document IDs and presentation do not enter the semantic split fingerprint.
    semantic_facts = [(doc.kind, doc.po == po, doc.item == item, doc.quantity, doc.unit_cents) for doc in documents]
    metadata = {
        "id": f"L{rng.getrandbits(64):016X}",
        "layout": layout,
        "language": language,
        "facts_sha256": digest(semantic_facts),
    }
    prompt = render(layout, language, invoice, f"V-{stem}", documents, rng)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    metadata["prompt_sha256"] = digest(messages)
    answer = {
        "invoice": typed(invoice),
        "order": typed(order),
        "receipt": None if matching_receipt is None else typed(matching_receipt),
    }
    return metadata, messages, answer


def cases(count, seed, layouts):
    rng = random.Random(f"procurement-linkage:{seed}")
    strata = tuple(product(layouts, LANGUAGES, RECEIPT_STATES))
    if count < len(strata):
        raise ValueError(f"Each split needs at least {len(strata)} rows for complete coverage.")
    plan = [strata[i % len(strata)] for i in range(count)]
    rng.shuffle(plan)
    return [make_case(rng, *flags) for flags in plan]


def generate(path, train_count, eval_count, train_seed, eval_seed):
    if train_seed == eval_seed:
        raise ValueError("Training and evaluation seeds must differ.")
    training = cases(train_count, train_seed, TRAIN_LAYOUTS)
    evaluation = cases(eval_count, eval_seed, EVAL_LAYOUTS)
    path.mkdir(parents=True, exist_ok=True)
    write_jsonl(
        path / "train.jsonl",
        (
            {**meta, "messages": [*messages, {"role": "assistant", "content": json_text(answer)}]}
            for meta, messages, answer in training
        ),
    )
    write_jsonl(
        path / "eval_inputs.jsonl", ({"id": meta["id"], "messages": messages} for meta, messages, _ in evaluation)
    )
    write_jsonl(path / "eval_gold.jsonl", ({**meta, "answer": answer} for meta, _, answer in evaluation))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--train-count", type=int, default=384)
    parser.add_argument("--eval-count", type=int, default=96)
    parser.add_argument("--train-seed", type=int, default=42001)
    parser.add_argument("--eval-seed", type=int, default=73111)
    args = parser.parse_args()
    try:
        generate(args.directory, args.train_count, args.eval_count, args.train_seed, args.eval_seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
