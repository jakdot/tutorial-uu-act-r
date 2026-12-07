"""
Agreement attraction, part 2: solutions to the exercises in section 5.

Runs on its own: python3 agreement_2_solutions.py
(The first part repeats the definitions from agreement_2_hybrid.ipynb.)
Each solution is marked with ===== SOLUTION ... =====; in the notebook,
paste only the solution parts.
"""

import pyactr as actr
import simpy
import pandas as pd
import matplotlib.pyplot as plt

actr.chunktype("word", "form category number function")
actr.chunktype("parse", "state cue_function verb_number argument retrieved_function")


def build_model(attractor_number, verb_number, **params):
    model = actr.ACTRModel(**params)

    # the two nouns, read earlier in the sentence, are in declarative memory
    model.decmem.add(actr.chunkstring(string="""
        isa         word
        form        key
        category    noun
        number      sg
        function    subject
    """))
    attractor_form = "cabinets" if attractor_number == "pl" else "cabinet"
    model.decmem.add(actr.chunkstring(string=f"""
        isa         word
        form        {attractor_form}
        category    noun
        number      {attractor_number}
        function    modifier
    """))

    # the goal: we are at the verb; it carries the retrieval cues
    model.goal.add(actr.chunkstring(string=f"""
        isa             parse
        state           verb
        cue_function    subject
        verb_number     {verb_number}
    """))

    model.productionstring(name="retrieve subject", string="""
        =g>
        isa             parse
        state           verb
        cue_function    =c
        verb_number     =n
        ==>
        =g>
        isa             parse
        state           retrieving
        +retrieval>
        isa             word
        category        noun
        function        =c
        number          =n
    """)

    model.productionstring(name="argument retrieved", string="""
        =g>
        isa             parse
        state           retrieving
        =retrieval>
        isa             word
        form            =form
        function        =func
        ==>
        =g>
        isa             parse
        state           done
        argument        =form
        retrieved_function        =func
    """)

    model.productionstring(name="retrieval failed", string="""
        =g>
        isa             parse
        state           retrieving
        ?retrieval>
        state           error
        ==>
        =g>
        isa             parse
        state           failed
    """)

    return model

common = dict(subsymbolic=True, instantaneous_noise=0.2, baselevel_learning=False,
              retrieval_threshold=-3, latency_factor=0.2)

# spreading activation from the goal buffer: W = 1, S = 2
spreading = dict(buffer_spreading_activation={"g": 1}, strength_of_association=2,
                 association_only_from_chunks=False)

# partial matching: each mismatching cue costs P = 1
partial = dict(partial_matching=True, mismatch_penalty=1)

models = {
    "spreading activation": {**common, **spreading},
    "partial matching": {**common, **partial},
    "both": {**common, **spreading, **partial},
}

def trial(attractor_number, verb_number, params):
    model = build_model(attractor_number, verb_number, **params)
    sim = model.simulation(trace=False, gui=False)
    start = None
    while True:
        try:
            sim.step()
        except simpy.core.EmptySchedule:
            return {"retrieved": None, "rt": None}
        event = sim.current_event
        action = str(event.action)
        if event.proc == "retrieval" and action == "START RETRIEVAL":
            start = event.time
        if event.proc == "retrieval" and action.startswith("RETRIEVED"):
            if action == "RETRIEVED: None":
                return {"retrieved": None, "rt": None}
            retrieved = "key" if "form= key" in action else "attractor"
            return {"retrieved": retrieved, "rt": event.time - start}

conditions = [("grammatical", "sg"), ("ungrammatical", "pl")]


def experiment(params, n=200):
    rows = []
    for grammaticality, verb_number in conditions:
        for attractor_number in ["sg", "pl"]:
            results = [trial(attractor_number, verb_number, params) for _ in range(n)]
            rts = [r["rt"] for r in results if r["rt"] is not None]
            rows.append({
                "sentence": grammaticality,
                "attractor": attractor_number,
                "mean RT (ms)": round(1000 * sum(rts) / len(rts)) if rts else None,
                "attractor retrieved (%)": round(100 * sum(r["retrieved"] == "attractor" for r in results) / n),
                "failed (%)": round(100 * sum(r["retrieved"] is None for r in results) / n),
            })
    return pd.DataFrame(rows)


def plot(results, title):
    fig, ax = plt.subplots(figsize=(4, 3))
    for sentence, part in results.groupby("sentence"):
        ax.plot(part["attractor"], part["mean RT (ms)"], "o-", label=sentence)
    ax.set_xlabel("attractor number")
    ax.set_ylabel("mean retrieval time (ms)")
    ax.set_title(title)
    ax.legend()
    plt.show()

def effects(results):
    rt = results.set_index(["sentence", "attractor"])["mean RT (ms)"]
    grammatical = rt["grammatical", "sg"] - rt["grammatical", "pl"]
    ungrammatical = (rt["ungrammatical", "pl"] - rt["ungrammatical", "sg"]
                     if pd.notna(rt["ungrammatical", "pl"]) else None)
    return {"grammatical (ms)": int(grammatical),
            "ungrammatical (ms)": None if ungrammatical is None else int(ungrammatical)}

# ===== SOLUTION TO EXERCISE 1 =====
# Two of many possible settings (1000 runs per condition, combined model):
#   latency_factor 0.06: grammatical about +3 ms, ungrammatical about -21 ms,
#     but all retrieval times shrink (about 30-110 ms)
#   instantaneous_noise 0.1: grammatical about +13 ms, ungrammatical about -36 ms
# Larger mismatch_penalty or smaller strength_of_association make the effects larger.

for label, change in [("latency factor 0.06", {"latency_factor": 0.06}),
                      ("noise 0.1", {"instantaneous_noise": 0.1})]:
    my_results = experiment({**models["both"], **change}, n=500)
    print(label, effects(my_results))
    print(my_results)

# ===== SOLUTION TO EXERCISE 2 =====
# build_model with presentation times for the two nouns
# (seconds before the verb, which is at time 0); needs baselevel_learning=True
build_model_without_times = build_model

def build_model(attractor_number, verb_number, key_time=-1.0, attractor_time=-0.5, **params):
    model = build_model_without_times(attractor_number, verb_number, **params)
    chunks = list(model.decmem)
    model.decmem.clear()
    for chunk in chunks:
        time = key_time if str(chunk.form) == "key" else attractor_time
        model.decmem.add(chunk, time=time)
    return model


# check: the attractor now has a higher base level than key
model = build_model("pl", "pl", **{**models["both"], "baselevel_learning": True}, activation_trace=True)
model.simulation(gui=False).run(1)

# experiment: same presentation time vs. more recent attractor
# (about -74 ms vs. -134 ms in ungrammatical sentences; the attractor is
# retrieved more often, because its base level is higher)
for label, times in [("same time", dict(key_time=-1.0, attractor_time=-1.0)),
                     ("attractor more recent", dict(key_time=-1.0, attractor_time=-0.5))]:
    my_results = experiment({**models["both"], "baselevel_learning": True, **times}, n=500)
    print(label, effects(my_results))
    print(my_results)

build_model = build_model_without_times   # back to the original


# ----- the reading model from exercise 3 (as given in the notebook) -----
# words on the screen carry their category and number: an extended visual chunk type
actr.chunktype("visual_word", "category number", include="_visual")
# the goal gets one more slot: the function of the next noun
actr.chunktype("parse", "state next_function cue_function verb_number argument retrieved_function")


def sentence(attractor_number, verb_number):
    """The screen: one dictionary per word, from left to right."""
    words = [("the", "det", None),
             ("key", "noun", "sg"),
             ("to", "prep", None),
             ("the", "det", None),
             ("cabinets" if attractor_number == "pl" else "cabinet", "noun", attractor_number),
             ("are" if verb_number == "pl" else "is", "verb", verb_number)]
    screen = {}
    for i, (form, category, number) in enumerate(words):
        screen[i + 1] = {"text": form, "position": (50 + 60 * i, 100), "category": category,
                         "visual_typename": "visual_word"}
        if number:
            screen[i + 1]["number"] = number
    return screen


def build_reading_model(**params):
    environment = actr.Environment(focus_position=(0, 100))
    model = actr.ACTRModel(environment, automatic_visual_search=False, **params)
    # vision; attended words are kept in a separate memory, so they do not compete in the retrieval
    model.visualBuffer("visual", "visual_location", actr.declarative.DecMem(), finst=30)
    # imaginal buffer: here we build the chunks for the words we store
    model.set_goal("imaginal", delay=0)

    model.goals["g"].add(actr.chunkstring(string="""
        isa             parse
        state           search
        next_function   subject
    """))

    # ----- reading: find the next word and attend to it (as in the counting model) -----
    model.productionstring(name="find word", string="""
        =g>
        isa             parse
        state           search
        ?visual_location>
        buffer          empty
        ==>
        =g>
        isa             parse
        state           attend
        ?visual_location>
        attended        False
        +visual_location>
        isa             _visuallocation
        screen_x        lowest
    """)

    model.productionstring(name="attend word", string="""
        =g>
        isa             parse
        state           attend
        =visual_location>
        isa             _visuallocation
        ?visual>
        buffer          empty
        state           free
        ==>
        =g>
        isa             parse
        state           encode
        ~visual_location>
        +visual>
        isa             _visual
        cmd             move_attention
        screen_pos      =visual_location
    """)

    # ----- PLACEHOLDER: replace this rule by rules for determiners, nouns, "to" and the verb -----
    model.productionstring(name="next word", string="""
        =g>
        isa             parse
        state           encode
        =visual>
        isa             visual_word
        value           =w
        ==>
        =g>
        isa             parse
        state           search
        ~visual>
    """)

    # ----- at the verb: retrieval, as before -----
    model.productionstring(name="retrieve subject", string="""
        =g>
        isa             parse
        state           verb
        cue_function    =c
        verb_number     =n
        ==>
        =g>
        isa             parse
        state           retrieving
        +retrieval>
        isa             word
        category        noun
        function        =c
        number          =n
    """)

    model.productionstring(name="argument retrieved", string="""
        =g>
        isa             parse
        state           retrieving
        =retrieval>
        isa             word
        form            =form
        function        =func
        ==>
        =g>
        isa             parse
        state           done
        argument        =form
        retrieved_function        =func
    """)

    model.productionstring(name="retrieval failed", string="""
        =g>
        isa             parse
        state           retrieving
        ?retrieval>
        state           error
        ==>
        =g>
        isa             parse
        state           failed
    """)

    return model, environment

# ===== SOLUTION TO EXERCISE 3 =====
# The rules that replace the placeholder "next word".

def add_reading_rules(model):
    del model.productions["next word"]   # in the notebook: just delete the placeholder rule

    model.productionstring(name="skip determiner", string="""
        =g>
        isa             parse
        state           encode
        =visual>
        isa             visual_word
        category        det
        ==>
        =g>
        isa             parse
        state           search
        ~visual>
    """)

    # a noun: build a word chunk in the imaginal buffer, with the expected function
    model.productionstring(name="encode noun", string="""
        =g>
        isa             parse
        state           encode
        next_function   =fn
        =visual>
        isa             visual_word
        value           =w
        category        noun
        number          =num
        ==>
        =g>
        isa             parse
        state           store
        ~visual>
        +imaginal>
        isa             word
        form            =w
        category        noun
        number          =num
        function        =fn
    """)

    # clearing the imaginal buffer stores the word chunk in declarative memory
    model.productionstring(name="store noun", string="""
        =g>
        isa             parse
        state           store
        =imaginal>
        isa             word
        ==>
        =g>
        isa             parse
        state           search
        ~imaginal>
    """)

    # after "to", the next noun is a modifier
    model.productionstring(name="preposition", string="""
        =g>
        isa             parse
        state           encode
        =visual>
        isa             visual_word
        category        prep
        ==>
        =g>
        isa             parse
        state           search
        next_function   modifier
        ~visual>
    """)

    # the verb: set the cues; then "retrieve subject" fires
    # (next_function is emptied, so that "modifier" does not spread activation)
    model.productionstring(name="verb", string="""
        =g>
        isa             parse
        state           encode
        =visual>
        isa             visual_word
        category        verb
        number          =n
        ==>
        =g>
        isa             parse
        state           verb
        next_function   None
        cue_function    subject
        verb_number     =n
        ~visual>
    """)


def read_sentence(attractor_number, verb_number, params, trace=False):
    model, environment = build_reading_model(**params)
    add_reading_rules(model)
    sim = model.simulation(realtime=False, gui=False, trace=trace,
                           environment_process=environment.environment_process,
                           stimuli=[sentence(attractor_number, verb_number)], triggers='', times=10)
    sim.run(5)
    return model


# one run with the full trace (ungrammatical, plural attractor)
model = read_sentence("pl", "pl", models["both"], trace=True)
print(model.goals["g"])
print(model.decmem)

# all four conditions (one run each; the result varies from run to run)
for grammaticality, verb_number in conditions:
    for attractor_number in ["sg", "pl"]:
        model = read_sentence(attractor_number, verb_number, models["both"])
        print(grammaticality, attractor_number, model.goals["g"])

# base-level learning: the nouns are stored at different times, so the attractor
# (read later) has a higher base level at the verb (about 0.8 vs 0.2) and wins the
# race more often, i.e., more attraction
model, environment = build_reading_model(**{**models["both"], "baselevel_learning": True},
                                         activation_trace=True)
add_reading_rules(model)
sim = model.simulation(realtime=False, gui=False, trace=False,
                       environment_process=environment.environment_process,
                       stimuli=[sentence("pl", "pl")], triggers='', times=10)
sim.run(5)


# ===== SOLUTION TO EXERCISE 4 =====
import io
import contextlib
import nltk

nltk.download("averaged_perceptron_tagger_eng", quiet=True)

# past tense: the tag (VBD) does not show number, so we add it by hand
VERB_NUMBER = {"was": "sg", "were": "pl"}


def categorize(word, tag):
    """Map a Penn Treebank tag onto the categories of our model: (category, number)."""
    if tag in ("NN", "NNP"):
        return "noun", "sg"
    if tag in ("NNS", "NNPS"):
        return "noun", "pl"
    if tag == "VBZ":
        return "verb", "sg"
    if tag == "VBP":
        return "verb", "pl"
    if word.lower() in VERB_NUMBER:
        return "verb", VERB_NUMBER[word.lower()]
    if tag == "DT":
        return "det", None
    if tag in ("TO", "IN", "WDT"):   # the next noun is not the subject (incl. relative "that")
        return "prep", None
    return "other", None             # adjectives, verbs without number marking (e.g., "promoted"), ...


def sentence_from_text(text):
    screen = {}
    for i, (word, tag) in enumerate(nltk.pos_tag(text.split())):
        category, number = categorize(word, tag)
        screen[i + 1] = {"text": word, "position": (50 + 60 * i, 100), "category": category,
                         "visual_typename": "visual_word"}
        if number:
            screen[i + 1]["number"] = number
    return screen


def add_skip_other(model):
    model.productionstring(name="skip other word", string="""
        =g>
        isa             parse
        state           encode
        =visual>
        isa             visual_word
        category        other
        ==>
        =g>
        isa             parse
        state           search
        ~visual>
    """)


def reading_trial(text, params):
    """Read one sentence; return the retrieved word and the retrieval time (None if failed)."""
    model, environment = build_reading_model(**params)
    add_reading_rules(model)
    add_skip_other(model)
    with contextlib.redirect_stdout(io.StringIO()):   # the environment prints every screen
        sim = model.simulation(realtime=False, gui=False, trace=False,
                               environment_process=environment.environment_process,
                               stimuli=[sentence_from_text(text)], triggers='', times=10)
        start = None
        while True:
            try:
                sim.step()
            except simpy.core.EmptySchedule:
                return {"retrieved": None, "rt": None}
            event = sim.current_event
            action = str(event.action)
            if event.proc == "retrieval" and action == "START RETRIEVAL":
                start = event.time
            if event.proc == "retrieval" and action.startswith("RETRIEVED"):
                if action == "RETRIEVED: None":
                    return {"retrieved": None, "rt": None}
                return {"retrieved": action.split("form= ")[1].split(",")[0], "rt": event.time - start}


for text in ["The tape from the popular singers were", "The tape that promoted the popular singers were"]:
    print(sentence_from_text(text))

rows = []
for connector in ["from", "that promoted"]:
    for verb in ["was", "were"]:                  # the head noun "tape" is singular
        for attractor in ["singer", "singers"]:
            text = f"The tape {connector} the popular {attractor} {verb}"
            results = [reading_trial(text, models["both"]) for _ in range(100)]
            rts = [r["rt"] for r in results if r["rt"] is not None]
            rows.append({"sentence": text,
                         "mean RT (ms)": round(1000 * sum(rts) / len(rts)),
                         "attractor retrieved (%)": sum(r["retrieved"] == attractor for r in results)})
print(pd.DataFrame(rows).to_string())
# The model shows the same pattern for both kinds of sentences (attraction in the
# ungrammatical sentences with "singers"), because the attractor is simply a non-subject
# noun in both. It does not capture that attractors in relative clauses are weaker.
