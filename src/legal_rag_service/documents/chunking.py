import re

def count_tokens(text, tokenizer):
    
    token_list = tokenizer.encode(text)
    return len(token_list)


def split_block(text, tokenizer, max_tokens=400):

    result = []
    current_words = []

    if count_tokens(text, tokenizer) <= max_tokens:
        return [text]

    words = text.split()

    result = overlap(words, max_tokens, 12, tokenizer)

    return result

def make_document_chunks(document, tokenizer, max_tokens=400):
    chunks = []
    blocks = document["blocks"]
    
    if document["kind"] == "legal_act":
        blocks = protect_lists(blocks, tokenizer, max_tokens)
    
    grouping_blocks = group_blocks(blocks, tokenizer, max_tokens, document["kind"])
    article_heading = None

    for block in grouping_blocks:
        first_string = block.split("\n", 1)[0]
        if document["kind"] == "legal_act" and first_string.startswith("Статья "):
            article_heading = first_string
        
        parts = split_block(block, tokenizer, max_tokens)

        for part_index, part in enumerate(parts):
            if chunks and part_index == 0:
                previous_chunk = chunks[-1]
                if article_heading and previous_chunk["article_heading"] == article_heading:
                    tail = " ".join(previous_chunk["text"].split()[-12:])
                    candidate = tail + "\n" + part 
                    if count_tokens(candidate, tokenizer) <= max_tokens:
                        part = candidate

            chunks.append({
                "text": part,
                "source_id": document["id"],
                "title": document["title"],
                "article_heading": article_heading,
                "url": document["url"],
                "chunk_index": len(chunks)
            })
    
    return chunks

def starts_new_section(block):
    return (
        block.startswith("Статья ")
        or re.match(r"^\d+(?:\.\d+)*\.\s", block) is not None
    )


def protect_lists(blocks, tokenizer, max_tokens):
    result = []
    i = 0

    while i < len(blocks):
        if blocks[i].rstrip().endswith(("следующих случаев:", "следующих случаях:", "следующих условий:")):
            j = i + 1
            while j < len(blocks) and not starts_new_section(blocks[j]) and blocks[j].rstrip().endswith(";"):
                j += 1
            if i + 1 < j < len(blocks) and not starts_new_section(blocks[j]) and blocks[j].rstrip().endswith("."):
                candidate = "\n".join(blocks[i: j + 1])
                if count_tokens(candidate, tokenizer) <= max_tokens:
                    result.append(candidate)
                    i = j + 1
                    continue
        result.append(blocks[i])
        i += 1

    return result

        
def group_blocks(blocks, tokenizer, max_tokens, kind):

    result = []
    current = []

    for block in blocks:
        if block.startswith("Статья ") and len(current) != 0:
            result.append("\n".join(current))
            current = []
        
        starts_point = re.match(r"^\d+(?:\.\d+)*\.\s", block) is not None
        current_has_point = any(re.match(r"^\d+(?:\.\d+)*\.\s", item) is not None
            for item in current)
        
        if kind == "legal_act" and starts_point and current_has_point:
            result.append("\n".join(current))
            current = []
        
        candidate = "\n".join(current + [block])
        
        if count_tokens(candidate, tokenizer) <= max_tokens:
            current.append(block)
        else:
            if len(current) != 0:
                result.append("\n".join(current))
            current = [block]

    if len(current) != 0:
        result.append("\n".join(current))
    
    return result


def overlap(words, max_tokens, overlap, tokenizer):

    result = []

    start = 0 
    while start < len(words):
        best_end = start
        for end in range(start + 1, len(words) + 1):

            candidate = " ".join(words[start: end])
            if count_tokens(candidate, tokenizer) > max_tokens:
                break
            else:
                best_end = end
        
        if start == best_end:
            raise ValueError("Одно слово превышает лимит токенов")


        result.append(" ".join(words[start: best_end]))

        if best_end == len(words):
            break
        elif best_end < len(words):
            start = max(start + 1, best_end - overlap)
        
    return result

