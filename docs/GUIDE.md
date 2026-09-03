# A complete walkthrough of this project

This document is written for someone who has never built a retrieval system
before. It starts from what the problem actually is, explains every idea before
using it, walks through the code in the order it was built, and finishes by
showing how to read the numbers we produced. If you read it from beginning to
end you should be able to rebuild this yourself and defend every decision in it.

There is no summary section. Everything is explained where it appears.

---

# Part 0 — The vocabulary of the domain

Before anything technical, here are the words this project uses constantly. If
you already know them, skip ahead.

**The SEC** is the United States Securities and Exchange Commission, the federal
agency that regulates companies whose shares trade on American stock exchanges.
Its central purpose is to make sure investors have accurate information, so it
requires every listed company to publish detailed reports on a fixed schedule.

**A 10-K** is the most important of those reports: the annual one. It runs
between one hundred and four hundred pages and its structure is prescribed by
law, which matters enormously for us. Every 10-K contains the same numbered
sections in the same order. Item 1 describes the business. Item 1A lists risk
factors. Item 7 is management's discussion of the financial results. Item 8
contains the audited financial statements. Because the structure is mandated,
we can parse any company's filing with the same code and know that "Item 1A"
means the same thing everywhere.

**EDGAR** is the SEC's public database, where every filing since the early
nineteen-nineties is available for free, with no account and no API key. It is
one of the largest well-structured public text corpora in existence, which is
why it makes an excellent subject for a retrieval system.

**A filing section** is what we treat as one document. Rather than indexing a
four-hundred-page 10-K as a single unit, we split it at the mandated Item
boundaries, so "NVIDIA's fiscal 2026 Item 1A" is one document with known
metadata: the company, the form type, the fiscal year and the section name.

The reason this corpus is genuinely hard, and therefore worth building against,
is that the mandated structure cuts both ways. It makes parsing easy and it makes
retrieval brutal, because every company is writing to the same legal template,
often in nearly identical language. Twelve companies describing supply chain risk
produce twelve passages that a search engine struggles to tell apart. That
difficulty is the entire subject of Part 7.

---

# Part 1 — The problem, before any solution

## 1.1 What a language model cannot do on its own

A large language model like GPT or Gemini has read an enormous amount of text,
but it has only read text that existed before its training finished, and it has
read none of your private documents at all. If you ask it "what did NVIDIA say
about export controls in its 2026 annual report", one of three things happens.
It may say it does not know, which is unhelpful. It may recall something vaguely
similar from training and present it confidently, which is worse, because you
cannot tell the difference between a real memory and an invented one. Or, if the
document is recent or private, it simply has nothing to draw on and makes
something up that sounds plausible.

The invented-but-plausible answer is the dangerous case. A model does not have a
feeling of uncertainty the way a person does. It produces the most likely next
words, and fluent wrong text is just as likely as fluent right text when the
model has no grounding.

## 1.2 The obvious fix and why it fails

The obvious fix is to paste the document into the question. If you want to ask
about NVIDIA's annual report, put the annual report in the prompt. This works
perfectly for one short document and fails immediately for anything real.

An SEC annual report, called a 10-K, is between one hundred and four hundred
pages. A single one is roughly half a million characters. Our corpus is thirty
eight of them. Even a model advertising a very large context window becomes slow
and expensive when you push a million characters into every question, and
accuracy actually drops, because the model has to find the relevant sentence
inside an ocean of irrelevant ones. You are paying to make the problem harder.

## 1.3 What retrieval-augmented generation actually is

Retrieval-augmented generation, usually shortened to RAG, is the response to
that. Instead of giving the model everything, you give it only the few passages
that are likely to contain the answer, and you tell it to answer only from
those. The name describes the two halves. Retrieval means finding the right
passages. Generation means writing the answer from them.

So a RAG system has two jobs, and they fail differently. If retrieval brings
back the wrong passages, the generator cannot recover, because the information
it needs is simply absent. If retrieval brings back the right passages but the
generator ignores them and invents something, the answer is wrong even though
the system technically found the truth. Most of this project is about the first
failure, because in practice it is the one that dominates: if you retrieve
badly, nothing downstream can save you.

---

# Part 2 — The ideas you need before reading any code

## 2.1 Embeddings, explained without mathematics

Computers cannot compare meaning directly. They compare numbers. An embedding
model is a neural network that takes a piece of text and returns a long list of
numbers, for example three hundred and eighty four of them, which is what the
model we use produces. That list is called a vector.

The useful property is this: the model is trained so that texts with similar
meaning produce similar lists of numbers. "The cat sat on the mat" and "a feline
rested on the rug" share almost no words, yet their vectors end up close
together, because the model learned during training that these sentences are
used in similar ways. Meanwhile "the cat sat on the mat" and "quarterly revenue
declined twelve percent" produce vectors that are far apart.

"Close together" has a precise meaning. Imagine each vector as an arrow starting
at the origin in a space with three hundred and eighty four dimensions. You
cannot picture that space, but the mathematics of angles works the same way it
does in two dimensions. Two arrows pointing in nearly the same direction have a
small angle between them, and we say those texts are similar. The measure is
called cosine similarity, and it is just the cosine of that angle: one when the
arrows point the same way, zero when they are perpendicular, negative when they
point in opposite directions.

This gives you search by meaning rather than search by words. That is the entire
foundation, and it is why a query like "how much money did they make" can find a
passage that says "total revenue was twenty one billion dollars" even though not
one word matches.

## 2.2 The limits of embeddings, which matter enormously later

There are two limits you must understand, because both of them caused real
problems in this project.

The first limit is that an embedding model can only read a limited amount of
text at once. The model we use, called `bge-small-en-v1.5`, reads at most five
hundred and twelve tokens. A token is roughly three quarters of a word, so five
hundred and twelve tokens is about two thousand characters, or three hundred and
fifty words. If you hand it more than that, the extra is silently thrown away.
This is why documents get cut into pieces at all.

The second limit is subtler and cost us a lot. One vector represents the whole
text you gave it, so it is a kind of average of everything in that text. If you
embed a single clear idea, the vector points firmly in one direction. If you
embed a paragraph containing five different ideas, the vector is a blend and
points somewhere in the middle, close to nothing in particular. And if you embed
a fragment that is only part of an idea, the vector is missing whatever the rest
of the idea would have contributed. Chunk size is therefore not a storage
detail. It decides what each vector is able to mean.

## 2.3 Chunking

Chunking is cutting documents into pieces small enough to embed. The naive way
is to cut every five hundred characters regardless of what is there, which
cheerfully slices sentences in half. Slightly better is to cut at natural
boundaries, preferring to split at a blank line between paragraphs, and only
splitting mid-sentence if a paragraph is itself too long. That is what this
project does, and you can read the actual implementation later in Part 5.

The important thing to hold onto is that chunking creates a tension you cannot
escape. Small chunks make precise vectors, because each one contains a single
idea, but they are poor material for answering, because they lack surrounding
context. Large chunks contain enough to answer from, but their vectors are
blurry averages. Everything people do about this is an attempt to get both.

## 2.4 The vector database

Once every chunk is a vector, answering a query means embedding the query and
finding the chunks whose vectors are closest to it. With thirteen thousand
chunks you could compare against every single one, which is called exhaustive
search, and it would be fast enough. With ten million you cannot, because
comparing against all of them for every query is too slow.

A vector database solves this with an approximate index. The most common one is
called HNSW, standing for hierarchical navigable small world, and the idea is to
build a graph where each vector is linked to its near neighbours, so that a
search can start anywhere and walk downhill towards the query rather than
checking everything. It is approximate: it may occasionally miss a true nearest
neighbour, and you trade a little accuracy for an enormous amount of speed. We
use Qdrant, which handles this for us.

## 2.5 The two families of search

There are two fundamentally different ways to search text, and understanding why
both exist explains a result we measured later.

Dense search is what we just described: embeddings and cosine similarity. It
matches meaning, so it handles paraphrase well. Its weakness is exact strings.
Embeddings are poor at rare identifiers, product codes, and precise numbers,
because those carry little semantic weight, and the model was never trained to
distinguish "21,403" from "10,080" the way it distinguishes "cat" from "dog".

Sparse search is the older, keyword-based family, and the standard method is
called BM25. It builds a table of which words appear in which documents, weighs
each word by how rare it is across the whole collection — a word appearing
everywhere tells you nothing, while a rare word is highly informative — and
scores a document by how many of the query's rare words it contains. It is
excellent at exact terms and useless at paraphrase, which is the mirror image of
dense search.

Because their strengths are complementary, the standard advice is to run both
and combine the results. That advice is repeated in almost every RAG article you
will read. In Part 7 you will see that on our corpus it made results worse, and
you will see exactly why.

## 2.6 Combining two ranked lists

If you do run two searches, you need a way to merge their results, and this is
harder than it looks because the two scores are not comparable. A cosine
similarity of 0.82 and a BM25 score of 14.3 live on different scales, and there
is no principled way to add them.

The standard solution is Reciprocal Rank Fusion. It ignores the scores entirely
and looks only at positions. A document appearing at position `r` in a list
contributes `1 / (k + r)` to its combined score, where `k` is a damping constant
conventionally set to sixty. Add up those contributions across every list a
document appears in, then sort. A document that both searches rank highly beats
a document that only one search loves, and no calibration is needed because
positions are always comparable.

Our implementation is short enough to read in full, in `src/rag/application/fusion.py`:

```python
def reciprocal_rank_fusion(rankings: list[list[ScoredChunk]], k: int = _RRF_K) -> list[ScoredChunk]:
    """Each appearance at rank r contributes 1 / (k + r); returns distinct chunks, best first."""
    fused_scores: dict[str, float] = {}
    chunks_by_id: dict[str, ScoredChunk] = {}

    for ranking in rankings:
        for rank, scored in enumerate(ranking, start=1):
            chunk_id = scored.chunk.id
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            chunks_by_id.setdefault(chunk_id, scored)

    ordered = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
    return [
        ScoredChunk(chunk=chunks_by_id[chunk_id].chunk, score=score) for chunk_id, score in ordered
    ]
```

Notice the property that matters and that bites us later: fusion weighs every
input list equally. If one of the two lists is mostly noise, fusion does not
notice or discount it. It faithfully averages a good ranking with a bad one and
gives you something in between.

---

# Part 3 — The techniques people layer on top, and what each is for

This is the part most articles present as a menu of things you should use. The
useful way to hold them is as answers to specific failures. If you do not have
the failure, you do not need the fix, and adding it costs you latency, money and
complexity for nothing.

## 3.1 Reranking

The failure it addresses: when your collection is large, the top results from a
fast search contain a lot of near-misses. Passages about the right topic that do
not actually answer the question.

The fix: use a fast search to get a wide net of candidates, perhaps the top
fifty, then re-score those fifty with a slower and more accurate model, and keep
the best few. The slow model is called a cross-encoder. The difference from an
embedding model is important. An embedding model reads the query and the passage
separately and compares the two summaries, which is fast, because passages can
be embedded once in advance. A cross-encoder reads the query and the passage
together, in one pass, so it can notice that a specific number in the passage is
the one the question asked for. That is far more accurate and far slower, and it
cannot be precomputed, because it depends on the pairing.

The cost is real. In our measurements a cross-encoder took between two and
thirty two seconds per query on a CPU, against fifty six milliseconds for the
search alone.

## 3.2 Small-to-big, also called parent-child

The failure it addresses: the tension from section 2.3. Small chunks rank well
but read badly.

The fix: cut each document twice. Make large parent chunks of a few thousand
characters, then cut each parent into small children of a few hundred. Embed and
search only the children, so matching is precise. But when a child matches,
return its parent, so the generator receives enough surrounding text to actually
write from. You match small and read big.

## 3.3 Neighbour windows

The failure it addresses: parent chunks have fixed boundaries decided when you
indexed, and if the answer happens to straddle one of those boundaries, you get
half of it and nothing can recover the other half.

The fix: forget the hierarchy. When chunk number seven matches, return chunks
six, seven and eight stitched together. The window is centred on whatever
actually matched, so no boundary can cut it. If two adjacent chunks both match,
their windows overlap and should be merged into one passage rather than returned
twice, otherwise you spend the answer's limited context on duplicated text.

This project implements both this and small-to-big, and treats the choice
between them as something to measure rather than assume.

## 3.4 Contextual retrieval, or making chunks self-describing

The failure it addresses: this is the one that turned out to matter most, so it
is worth stating carefully.

Take a sentence out of a filing: "revenue increased twelve percent compared to
the prior period". On its own, that sentence does not say which company it is
about, which year, or which part of the business. Now consider that every large
technology company files a report containing sentences almost exactly like it.
When you embed that chunk, the vector encodes "revenue went up by a bit" and
nothing else, because nothing else is in the text. Apple's version and Intel's
version produce nearly identical vectors. No search can separate them, because
the information needed to separate them was never in the text you embedded.

The fix: before embedding, prepend a short description of what the chunk is.
Anthropic published this idea under the name contextual retrieval, using a
language model to write a sentence of context for every chunk. That works, but
it costs one model call per chunk, which for a corpus of thirty three thousand
chunks is thirty three thousand calls.

This project noticed something that made it far cheaper. When a corpus already
knows what its documents are — and an SEC filing knows its company, its form
type, its fiscal year and its section — you can write that description directly
from the metadata, deterministically, with no model at all. Free, instant, and
incapable of hallucinating. We kept the model-written version for corpora that
arrive without metadata, and made the system choose per document. Part 7 shows
what this was worth.

## 3.5 Metadata filtering

The failure it addresses: the same near-duplicate problem, from the other side.

The fix: store structured fields alongside each chunk — company, year, section —
and when the query mentions one, restrict the search to matching chunks before
ranking. If the user asks about AMD, do not even consider Intel's chunks.

This is powerful but conditional. It only works when the query actually names a
filterable value, and it depends on something correctly extracting that value
from the question. If the extractor invents a filter that matches nothing, you
get zero results, which is a worse failure than a mediocre ranking. Our
retrieval code guards against exactly that, and you will see the guard in Part 5.

## 3.6 Query routing and multi-query

The failure it addresses: a vague or compound question does not match any single
passage well. "Compare the supply chain risks of AMD and Intel" has no single
right answer chunk.

The fix: use a small language model to read the question first, decide what kind
of question it is, split it into several sub-questions, and extract any filters
it implies. Search each sub-question separately and fuse the results.

## 3.7 The ones we deliberately did not build

Two more appear in every survey and we did not use them, which is worth being
able to explain.

RAPTOR builds a tree by repeatedly clustering chunks and writing summaries of
each cluster, so that broad questions can be answered from a summary rather than
from a passage. GraphRAG extracts entities and relationships into a graph and
answers questions by traversing it. Both target genuinely global questions,
things like "what themes recur across this whole collection", which top-k
retrieval fundamentally cannot answer because no single chunk contains the
answer. Both are also expensive to build and to keep up to date. Our questions
are lookups against specific filings, so neither would have earned its cost, and
building them would have been decoration rather than engineering.

---

# Part 4 — The two corpora, and why there are two

A retrieval system tuned on one collection and reported on that same collection
has proven nothing. You can always make numbers go up on the data you tuned
against, and you have no way of knowing whether you found a real improvement or
merely fitted your own test. So this project was measured on two collections
chosen to be as different from each other as possible.

## 4.1 The development corpus: annual reports

The first is SEC filings, described in Part 0. Thirty eight annual reports from
twelve companies, split into their mandated sections, giving documents of roughly
fifty thousand characters each, every one carrying structured metadata: which
company, which form, which fiscal year, which section.

This corpus is hard in a specific and useful way. Because the structure and much
of the language is prescribed by law, twelve companies describing supply chain
risk produce twelve passages that read almost identically. That makes it an
excellent test of whether a system can distinguish documents that are genuinely
similar in wording but must never be confused with one another.

## 4.2 The test corpus: scientific abstracts

The second is BEIR SciFact: five thousand one hundred and eighty three
scientific paper abstracts with three hundred queries and official relevance
judgements made by humans.

Look at how thoroughly it differs. Its documents are thirteen hundred characters
rather than fifty thousand, so nearly forty times shorter. It carries no metadata
beyond a title, so the enrichment strategy that works on filings has almost
nothing to work from. Its language is scientific rather than legal. Its labels
were produced by human annotators rather than derived by us. And critically,
other researchers publish their scores on exactly this dataset, so a number here
can be compared against systems built by people who have never seen our code.

## 4.3 What the second corpus was for, and what it caught

The purpose of the second corpus was to find out whether the design generalises
or whether it had quietly become a set of parameters that only suit long
documents with rich metadata.

It found exactly that, immediately. Our first run scored 0.550 against a
published figure of 0.713 for the very same embedding model, and since the model
was identical, the gap could only be our own pipeline. It was: chunk sizes
chosen for fifty-thousand-character filing sections were cutting thirteen-hundred
character abstracts into three fragments, so each vector represented a third of
an argument. On the first corpus this was invisible, because no document there is
ever short enough for the question to arise.

Fixing it was worth 0.166, which is more than every other technique in this
project combined, and we would never have found it without a corpus shaped
differently from the one we developed against.

That is the argument for having two: not thoroughness for its own sake, but
because the second one is the only thing that can tell you which of your
decisions were principles and which were accidents.

---

# Part 5 — Building the system, in the order it was built

## 5.1 The architectural decision, and why it earned its keep

Before writing any retrieval logic, the project settled on a structure called
hexagonal architecture, also known as ports and adapters. The idea is simple to
state. You define interfaces for everything that touches the outside world — an
interface for embedding text, an interface for storing vectors, an interface for
calling a language model. These interfaces are called ports. The real
implementations that talk to Qdrant or OpenRouter are called adapters. Your
business logic depends only on the ports, never on the adapters.

The rule is that dependencies point inward. The core knows nothing about Qdrant.
Qdrant knows about the core.

```
      api/  ──────┐                    ┌────── adapters/
   (FastAPI edge) │                    │  (vendors & formats)
                  ▼                    ▼
             application/  ──uses──▶  ports/  ◀──implements──
              (use cases)          (9 interfaces)
                  │
                  ▼
              domain/   ← plain data, standard library only
```

This is often over-engineering. In this project it paid for itself repeatedly
and in ways nobody planned. When an API quota ran out mid-project, we swapped
hosted embeddings for a model running on the local CPU, and not one line of
retrieval, answering or API code changed. When Docker crashed twice and took the
vector database with it, we switched Qdrant from a server to an embedded
in-process library by changing how one object was constructed. When we wanted to
know whether reranking was worth its cost, we could run four different rerankers
against the same index because each was just another implementation of the same
interface.

The reason to mention this is that in an interview, "I used hexagonal
architecture" is a weak answer, while "I swapped the embedding provider, the
reranker, the expansion strategy and the vector store deployment mode without
touching a use case, and here are the four times that saved the project" is a
strong one.

### Is this domain-driven design?

Partly, and it is worth being precise about which parts, because claiming more
than you did is the fastest way to lose credibility when someone asks a follow-up
question.

Domain-driven design, as Eric Evans described it, is a set of ideas for building
software around a complex business domain. Some of its ideas are strategic, about
how to divide a large system: bounded contexts, context maps, the relationships
between separate models. Others are tactical, about how to build within one
context: entities, value objects, aggregates that enforce invariants, repositories
that hide storage, domain services, domain events, and above all a ubiquitous
language shared between the code and the people who understand the business.

Here is what this project genuinely takes from that.

The **ubiquitous language** is real and deliberate. The types are called
`Document`, `Chunk`, `Citation`, `Answer`, `RoutedQuery`. Those are the words an
analyst would use for the same concepts. There is no `DataRecord` or `TextBlob`
anywhere in the domain, and when we introduced the idea of widening a match into
a readable passage, we named it `ContextExpander` rather than something
mechanical, because "expand the context" is what a person would actually say.

The **value objects** are real. Every domain type is a frozen dataclass, which
means it is immutable and compares by value rather than identity. Two `Chunk`
instances with the same fields are the same chunk. That is the definition of a
value object, and it is why the entire domain layer is safe to pass around and
trivial to test.

The **domain behaviour** exists, though there is not much of it. `embedding_text`
is a property on `Chunk` that decides what the machine reads versus what the
human reads. That is a rule about the domain living on the domain object, rather
than being scattered through the services that use it.

The **repository pattern** is present in spirit. `DocumentStore` and `VectorStore`
are interfaces expressed in domain terms — fetch these chunks, search for chunks —
with all storage detail hidden behind them.

And here is what this project does **not** have, which you should say plainly.

There are no **aggregates** enforcing invariants, because this domain has almost
no invariants to enforce; a chunk does not need to protect a business rule the way
an order or an account does. There are no **domain events**, because nothing here
reacts to something else having happened. There is only one **bounded context**,
so all of the strategic side of domain-driven design is simply not exercised. And
the domain objects are mostly data with very little behaviour, which a strict
reading would call an anaemic domain model.

The honest description is therefore: **hexagonal architecture, with a
domain-centric layering and domain-driven design's vocabulary discipline, in a
domain that is too simple to need most of the tactical patterns.** That is not a
weaker claim than "I used DDD" — it is a more credible one, because it shows you
know what the patterns are for and chose the ones that applied.

The deeper point is that the architecture was chosen for a specific, predicted
reason: this was going to be an experiment-heavy project, where the answer to
"which embedding model, which reranker, which chunking strategy" was unknown at
the start and could only be found by measurement. An architecture whose entire
purpose is making implementations swappable is exactly the right bet when you
know in advance that you will be swapping implementations. It would have been
over-engineering for a system with one fixed vendor and no open questions.

## 5.2 The domain: plain data with no dependencies

The innermost layer is just data structures. They import nothing except the
Python standard library. Here is the real file, `src/rag/domain/models.py`, with
the important parts:

```python
@dataclass(frozen=True, slots=True)
class Document:
    """A source document as delivered by a DocumentSource (e.g. one SEC filing section)."""
    id: str
    content: str
    metadata: Metadata = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    document_id: str
    content: str
    index: int
    metadata: Metadata = field(default_factory=dict)
    parent_id: str | None = None
    context: str | None = None

    @property
    def embedding_text(self) -> str:
        if self.context:
            return f"{self.context}\n\n{self.content}"
        return self.content
```

Two details in `Chunk` are the whole project in miniature, so read them slowly.

`index` is the chunk's position within its document, counting from zero. It looks
trivial. It is what makes neighbour windows possible at all, because "give me the
chunks either side of this one" is a query about position.

`embedding_text` is the single most important property in the codebase. It is
what gets embedded and indexed, while `content` is what a human eventually reads.
When `context` is set, the two differ: the description is prepended for the
machine and hidden from the reader. Every later result about self-describing
chunks flows through this three-line property. It also caused a real bug, which
you will read about in Part 7, because for a while the reranker was scoring
`content` while retrieval had matched on `embedding_text`.

## 5.3 The ports

There are nine interfaces. Each answers one question.

| Port | The question it answers |
|---|---|
| `ChunkingStrategy` | how does a document become retrievable pieces? |
| `ChunkEnricher` | how does a chunk say what it is? |
| `EmbeddingProvider` | how does text become a vector? |
| `VectorStore` | how are vectors stored and searched? |
| `ContextExpander` | how does a match become a readable passage? |
| `Reranker` | how are candidates reordered for precision? |
| `ChatModel` | how do we call a language model? |
| `DocumentSource` | where do documents come from? |
| `DocumentStore` | how do we fetch chunks by identity or position? |

They are deliberately small. Here is the whole enrichment port:

```python
class ChunkEnricher(ABC):
    @abstractmethod
    async def enrich(self, document: Document, chunks: list[Chunk]) -> list[Chunk]:
        """Return the chunks with ``context`` filled in where possible."""
```

One method. That is what makes three completely different strategies
interchangeable.

## 5.4 Getting the data

SEC filings come from a government system called EDGAR. It is free and needs no
key, but it has rules: you must identify yourself in a User-Agent header with a
real name and email, and you must not exceed ten requests per second. Our client
in `src/rag/adapters/edgar/client.py` enforces the rate limit itself with a lock
and a timestamp, so we are polite by construction rather than by luck.

The filings arrive as HTML. We convert them to plain text with the standard
library's HTML parser, then split them into their numbered sections — Item 1 for
the business description, Item 1A for risk factors, Item 7 for management
discussion, and so on — because those section names become metadata, and metadata
is what later makes chunks self-describing.

This is where the project met reality. Intel's filings put the entire list of
items at the *end* of the document as an index, so our parser matched that index,
produced a handful of tiny sections, and silently discarded five hundred and
sixty six thousand characters of actual content. Intel contributed six thousand
characters to the corpus instead of one point six million.

The fix was not to special-case Intel. It was to notice when the parse is not
credible: if the sections we found do not account for at least half the document,
we conclude the structure was not found and keep the filing whole rather than
throwing most of it away. That is a general defence against a general class of
problem, and it is the sort of thing worth talking about in an interview, because
it shows the difference between making one file work and making the pipeline
trustworthy.

## 5.5 Chunking, and the parameter that cost us the most

The splitter tries separators in order of preference: two newlines first, which
means a paragraph break, then a single newline, then a full stop followed by a
space, then finally a plain space. It only moves to a finer separator when a
piece is still too large, and it greedily packs consecutive pieces together so
chunks come out near the target size rather than tiny.

On top of that, `ParentChildChunker` produces large parents and small children,
as described in section 3.2.

Then there is a third parameter, which we added only after an external benchmark
embarrassed us:

```python
def chunk(self, document: Document) -> list[Chunk]:
    content = document.content.strip()
    if len(content) <= self._whole_below:
        return [Chunk(id=f"{document.id}:0", document_id=document.id,
                      content=content, index=0, metadata=dict(document.metadata))]
    ...
```

If a document is already short enough for the embedding model to read entirely,
do not cut it at all. This sounds obvious once stated. We did not do it at first,
because our corpus was SEC sections of fifty thousand characters, where the
question never arises. When we ran a public benchmark whose documents are
thirteen hundred character scientific abstracts, we were chopping each one into
three fragments and destroying it. Part 7 has the number: this single change was
worth 0.166 on that benchmark, which is enormous.

The general lesson is that a chunking parameter tuned on one corpus is not a
universal truth, and the way you find that out is by running a corpus that is
shaped differently.

## 5.6 Enrichment: the idea that mattered most

Three strategies implement the one port.

`MetadataEnricher` is deterministic and free. The whole class:

```python
class MetadataEnricher(ChunkEnricher):
    def __init__(self, fields: tuple[str, ...] | None = None) -> None:
        self._fields = fields

    async def enrich(self, document: Document, chunks: list[Chunk]) -> list[Chunk]:
        context = _render(document.metadata, self._fields)
        if not context:
            return chunks
        return [replace(chunk, context=context) for chunk in chunks]


def _render(metadata: Metadata, fields: tuple[str, ...] | None) -> str:
    names = fields if fields is not None else tuple(metadata)
    return " | ".join(f"{name}: {metadata[name]}" for name in names if name in metadata)
```

A chunk that previously went into the index as

> Revenue increased twelve percent compared to the prior period.

now goes in as

> company: NVDA | form_type: 10-K | fiscal_year: 2026 | section: Item 7
>
> Revenue increased twelve percent compared to the prior period.

The reader still sees only the second part. The embedding model sees both. The
company name is now inside the vector, which means two companies' near-identical
sentences finally produce different vectors.

`LlmEnricher` does the same job with a language model, for corpora that arrive
with no useful metadata. It costs one call per chunk and it can hallucinate, so
it is the fallback rather than the default. It asks for structured JSON output
rather than free text, because we learned the hard way that a model asked for
plain text will happily narrate its reasoning, and that narration would have been
embedded into the index as though it were content.

`AdaptiveEnricher` chooses between them per document:

```python
async def enrich(self, document: Document, chunks: list[Chunk]) -> list[Chunk]:
    if self._describes_itself(document):
        return await self._from_metadata.enrich(document, chunks)
    return await self._from_model.enrich(document, chunks)

def _describes_itself(self, document: Document) -> bool:
    return all(field in document.metadata for field in self._required_fields)
```

The decision is per document, not per corpus, so a mixed collection where some
documents carry metadata and others do not gets the cheap path where it can and
the expensive path only where it must.

## 5.7 Retrieval

Here is the entire retrieval flow, from `src/rag/application/retrieval.py`:

```python
async def retrieve(self, routed: RoutedQuery, top_k: int = 8) -> list[ScoredChunk]:
    """Search every sub-query, fuse, widen each match, rerank."""
    fused = await self._search_all(routed.sub_queries, routed.filters)
    if not fused and routed.filters:
        logger.info("no matches under filters %s, retrying unfiltered", routed.filters)
        fused = await self._search_all(routed.sub_queries, {})
    candidates = await self._expander.expand(fused[: self._rerank_candidates])
    return await self._reranker.rerank(routed.original, candidates, top_k)
```

Four steps, and the second one is a guard worth understanding. The router is a
language model reading the question and guessing filters, and language models
sometimes guess wrong. We watched ours decide a question was about quarterly
filings when our corpus contains only annual ones, which matched zero chunks and
returned nothing at all. An empty result is a worse failure than an imperfect
ranking, so if a filtered search finds nothing, we retry without the filters. The
system degrades to merely mediocre instead of failing completely.

Notice also what this method does not contain. There is no mention of Qdrant, no
mention of any particular model, no mention of a specific reranker. Everything is
an injected interface, which is exactly why we could later run the same code
against eighteen different configurations to find out which was best.

## 5.8 Answering with citations

The generator is given numbered sources and instructed to use only them, to cite
every claim with a marker like `[1]`, and to say plainly when the sources do not
contain the answer.

Then, crucially, we do not trust it. After generation we parse the `[n]` markers
out of the text with a regular expression and map each one back to the chunk it
refers to, discarding any marker that points at a source number which does not
exist. The model is asked to cite; the system verifies the citations. That
difference is the third business rule made real in code.

---

# Part 6 — How to measure any of this

Everything above is a claim. This part is how you find out whether the claims are
true, and it is the half of the project that most tutorials skip entirely.

## 6.1 What you need before you can measure anything

You need a set of questions, and for each question, the identifier of the
document that actually answers it. That is called a golden set, and it is the
ruler you measure against.

We built ours from the corpus itself, without a language model, by writing
question templates and pairing each with the section that answers it, then
verifying that pairing against the real text before writing it out. If a
template claims Item 7A answers a question about the yield curve, the generator
checks that Item 7A actually contains the words "yield curve", and refuses to
emit the pair if it does not. A golden set with wrong labels is worse than no
golden set, because it produces confident numbers that mean nothing.

Every question names a company, like "AMD: what are the risks from export
controls", because that is precisely the hard case from business rule one.

## 6.2 The three metrics, explained properly

Suppose a question has three correct documents, and we ask for the top five. The
system returns, in order: one correct, one wrong, one correct, one wrong, one
wrong.

**Recall@5** asks: of all the documents that should have been found, what
fraction appeared? We found two of the three, so recall is 0.67. It ignores the
order entirely. It is a measure of coverage.

**MRR**, mean reciprocal rank, asks: how quickly did we reach the first correct
answer? The first hit was at position one, so the score is one divided by one,
which is 1.0. If the first hit had been at position three, it would be one third.
It only looks at the first correct result and ignores everything after, which
makes it the right metric when the user needs one good answer and nothing more.

**nDCG@5**, normalised discounted cumulative gain, is the one to trust, because
it accounts for both how many you found and where they were. Each correct
document earns a score based on its position, specifically one divided by the
base-two logarithm of the position plus one. Position one earns 1.00, position
two earns 0.63, position three earns 0.50, and so on down. Add up what you
earned. Then work out what a perfect ranking would have earned — three correct
documents at positions one, two and three, giving 1.00 plus 0.63 plus 0.50, which
is 2.13. Divide your score by the perfect score. In our example we earned 1.00 at
position one and 0.50 at position three, totalling 1.50, and 1.50 divided by 2.13
is 0.70.

The normalisation is what makes nDCG comparable across questions with different
numbers of correct answers, and it is why it is the number reported in papers.

Here is the actual implementation, which is short enough that you should read it
and confirm it matches the explanation:

```python
def ndcg_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    if not relevant:
        return 0.0
    ranking = _unique(retrieved)[:k]
    hits = enumerate(ranking, start=1)
    dcg = sum(_gain(position) for position, doc_id in hits if doc_id in relevant)
    ideal = sum(_gain(position) for position in range(1, min(len(relevant), k) + 1))
    return dcg / ideal


def _gain(position: int) -> float:
    return 1.0 / math.log2(position + 1)
```

## 6.3 The second way we measured: probes from the corpus itself

A hand-built golden set is small. Ours has seventy one questions. To measure at a
larger scale without labelling anything, we used a trick that is standard in the
research literature under the name inverse cloze task.

Take a random chunk. Lift one sentence out of it. Use that sentence as a search
query. The chunk it came from is, by construction, a correct answer. Now you can
generate thousands of questions from any corpus with no human effort at all.

This worked, but only after two corrections that are themselves instructive.

The first correction: our initial run reported zero percent accuracy, which was
alarming until we realised the benchmark was wrong rather than the system.
Retrieval returns parent chunks, while probes were drawn from child chunks, so an
exact match was impossible by construction. We were measuring an artefact of our
own harness.

The second correction: many of the remaining failures were queries like "a
control system can provide only reasonable, not absolute, assurance", which is
legally mandated boilerplate appearing word for word in every single filing. No
retriever can identify which company that sentence came from, because the
sentence genuinely does not identify one. Scoring that as a miss measures the
ambiguity of the probe, not the quality of the system. We restricted probes to
sentences unique to one document, and dropped table-of-contents debris like
"Financial Statements and Supplementary Data, 46", which is a page number
masquerading as a question.

Those two fixes moved the measured score from seventy nine percent to eighty five
percent without changing the system at all. The lesson worth carrying: when you
build a benchmark, a portion of what it reports is always noise from the
benchmark itself, and finding that portion is part of the work.

## 6.4 The third way: an external, public benchmark

Measuring only against your own corpus and your own golden set has a fundamental
weakness. You can only compare yourself to yourself. You have no idea whether
0.80 is excellent or embarrassing.

BEIR is a public suite of retrieval datasets that published research reports
scores on. We used SciFact: five thousand one hundred and eighty three scientific
abstracts, three hundred queries, with official relevance judgements produced by
humans. Because other systems publish nDCG@10 on exactly this dataset, our number
becomes directly comparable to theirs.

That comparison is what turns "my system scores 0.80 on questions I wrote myself"
into "my system scores 0.732 on a standard benchmark, above ColBERT and BM25",
and only the second sentence means anything to a stranger.

---

# Part 7 — What we found, and how to read it

## 7.1 Does making chunks self-describing actually help?

We built two indexes over identical data — the same thirteen thousand three
hundred and eleven chunks from five companies, the same embedding model, the same
seventy one questions. The only difference was whether chunks carried the
metadata description. All numbers are nDCG@5.

| approach | raw chunks | self-describing chunks |
|---|---|---|
| dense only | 0.307 | **0.734** |
| sparse only (BM25-style) | 0.218 | 0.263 |
| hybrid, dense + sparse fused | 0.294 | 0.600 |
| hybrid + small-to-big + rerank | 0.337 | 0.663 |
| hybrid + small-to-big + rerank + filter | 0.677 | 0.781 |
| dense + filter | 0.714 | 0.797 |
| **dense + small-to-big + filter** | 0.722 | **0.805** |
| dense + small-to-big + rerank + filter | 0.731 | 0.811 |

Read the first row first, because it is the headline. Plain dense search went from
0.307 to 0.734 — it more than doubled — purely because chunks now say which
company and period they belong to. Nothing about the search changed. The
information was simply present in the vector for the first time.

Now compare two specific cells. The full elaborate pipeline on raw chunks scores
0.677. The simplest possible search on self-describing chunks scores 0.734, and
does it in fifty six milliseconds against roughly one and a half seconds. All that
machinery existed to compensate for chunks that could not identify themselves,
and once they can, it is mostly overhead.

## 7.2 Two things everyone recommends that made our results worse

**Hybrid search.** Look at the self-describing column: dense alone gets 0.734,
and adding sparse search brings it *down* to 0.600. This is not a small effect.
The explanation is in section 2.6 — fusion weighs both lists equally. Our sparse
leg scores 0.263 on its own, because every filer uses identical vocabulary and
keyword matching cannot separate them. Blending a good ranking with a bad one
gives you something in between, and that is precisely what happened.

**Reranking.** Compare the last two rows: 0.805 without a reranker, 0.811 with
one. Six thousandths of a point, in exchange for going from forty milliseconds to
over a second. On the public benchmark the trade was even starker: 0.716 at fifty
six milliseconds versus 0.732 at fifteen point seven seconds. That is two percent
more accuracy for two hundred and eighty times the latency.

Neither result means these techniques are bad. It means they are answers to
failures we did not have. Reranking earns its cost when the first stage genuinely
cannot separate candidates. Once chunks identify themselves, the first stage
separates them easily, and the reranker has almost nothing left to fix.

## 7.3 A bug the measurements caught

An early version of the self-describing experiment showed reranking making things
dramatically *worse* — 0.663 down to 0.384. That is far too large to be a tuning
issue, and it turned out to be a genuine defect in our code.

The description lived in `embedding_text`, but every reranker was scoring
`chunk.content`. The reranker was therefore blind to the company name that the
first stage had just used to find the chunk, so it re-sorted purely by topic and
mixed the companies back together. It was actively undoing the work of the stage
before it.

A second defect compounded it: parent chunks were never enriched at all, only
children, so small-to-big expansion threw the description away before either the
reranker or the generator ever saw it.

Both are fixed. The reason to tell the story is that neither bug produced an
error, a crash or a failing test. The system worked, quietly and worse. Only a
controlled A/B comparison could reveal it, which is the strongest argument for
building the measurement harness that exists in this repository.

## 7.4 The public benchmark

This is the result to lead with when talking to strangers, because it is
verifiable.

| system | nDCG@10 | latency |
|---|---|---|
| **ours: hybrid + bge-reranker** | **0.732** | 15.8 s/query |
| ours: dense + bge-reranker | 0.725 | 32.8 s/query |
| **ours: dense** | **0.716** | **0.06 s/query** |
| bge-small-en-v1.5, whole document *(published)* | 0.713 | — |
| ours: dense + MiniLM-L12 | 0.713 | 4.9 s/query |
| ours: hybrid | 0.695 | 0.7 s/query |
| SPLADEv2 *(published)* | 0.693 | — |
| ColBERT *(published)* | 0.671 | — |
| BM25, Anserini *(published)* | 0.665 | — |
| ANCE *(published)* | 0.507 | — |
| ours: sparse | 0.456 | 0.8 s/query |
| DPR *(published)* | 0.318 | — |

Two separate things to notice.

Our best configuration reaches 0.732, above every published baseline listed.

But the more useful row is the third: plain dense search at 0.716 in fifty six
milliseconds, which already beats the published figure for the very same
embedding model, and does it two hundred and eighty times faster than the
configuration that edges past it.

And the history of that number is the most instructive part of all. Before we
stopped splitting short documents, the same system scored **0.550**. The chunking
fix was worth 0.166. Everything else layered on top was worth 0.016. That ratio —
ten to one in favour of the boring parameter — is the single most useful thing
this project learned.

## 7.5 Being honest about the weaknesses

Our sparse implementation is genuinely poor: 0.456 against published BM25's
0.665. It is term frequency over hashed tokens with the database supplying the
inverse-document-frequency part, not a properly tuned BM25 with document-length
normalisation. A better sparse implementation might well make hybrid search
worth having, and our conclusion should be read as "hybrid did not help with
*this* sparse implementation" rather than as a universal claim.

Answer quality has not been measured at all. Every number in this document is
about retrieval. Whether the generated answers are faithful to their sources,
whether the citations point at the right places, and whether the system really
refuses when it should, are all untested. The machinery to test them exists and
has unit tests, but it has never been run against real data. That is the largest
remaining gap in the project and it should be stated plainly rather than glossed
over.

---

# Part 8 — How to reproduce all of this

The repository lives on this machine at `C:\rag` and is a git repository with
forty seven commits on the `main` branch. There is currently **no remote**, so it
exists only locally. To publish it, create an empty repository on GitHub and then
run, from `C:\rag`:

```sh
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
git push origin learn/rebuild
```

The second branch, `learn/rebuild`, is a teaching version: the same tests and
interfaces with the implementations removed, plus a `LEARNING_PATH.md` that walks
through rebuilding each piece yourself. If you want to prove to yourself that you
understand this, work through that branch and make the tests pass.

To run things:

```sh
uv sync --group dev

# the fast test suite: no network, no models, no docker
uv run pytest -q -m "not slow"

# download filings (needs a real name and email for the SEC)
uv run python scripts/download_edgar.py --tickers NVDA,AMD,INTC --since 2023 --out data/edgar

# index them, entirely on your own machine
RAG_QDRANT__PATH=data/qdrant_local uv run python scripts/ingest.py --data data/edgar

# build a golden set and compare every architecture against it
uv run python scripts/make_edgar_golden.py --data data/edgar --out eval/golden.jsonl
uv run python scripts/benchmark_retrieval.py --golden eval/golden.jsonl --k 5

# the public benchmark
uv run python scripts/beir_ingest.py --dataset data/beir/scifact
uv run python scripts/beir_benchmark.py --dataset data/beir/scifact --k 10
```

Setting `RAG_QDRANT__PATH` runs the vector database inside the Python process,
so nothing needs Docker. Retrieval and indexing require no API key whatsoever;
only answer generation calls out to a model.

---

# Part 9 — How to talk about this

If someone asks what you built, the weak answer is a list of techniques. The
strong answer is a decision with a number attached. Some you can defend:

On chunking: "chunk size is not a storage detail, it decides what a vector can
mean. On a public benchmark, sizing chunks to the embedding model's context was
worth 0.166 nDCG, while everything I layered on top was worth 0.016."

On reranking: "I measured it rather than assuming it. Two percent more accuracy
for two hundred and eighty times the latency, so it is off by default and there
is a config flag for corpora where the first stage is genuinely weak."

On hybrid search: "it made my results worse, because reciprocal rank fusion
weighs both lists equally and my sparse leg was noise on a corpus where every
document uses the same vocabulary. I can show you the number."

On architecture: "ports and adapters, and it earned its keep four times — I
swapped the embedding provider, the reranker, the expansion strategy and the
vector store deployment mode without changing a single use case."

On evaluation: "three harnesses. A hand-verified golden set, a self-supervised
probe generator that turns any corpus into thousands of questions, and a public
benchmark so the number means something to someone who has never seen my data."

And the one that shows the most maturity, because it is an admission: "answer
quality is still unmeasured. Everything I have shown you is retrieval. The judge
is written and unit-tested but has not been run against real data, so I am not
going to claim the answers are faithful until I have checked."
