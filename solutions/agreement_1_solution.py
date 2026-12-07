"""
Agreement attraction, part 1: solutions to exercises 3 and 4.

The full model from agreement_1_symbolic.ipynb plus the solutions (marked
below). Runs on its own: python3 agreement_1_solution.py
Exercise 3: timing the retrieval while stepping through the model.
Exercise 4: in the notebook, paste only the two solution rules into a new cell
after the other rules and before running the model.
"""

import pyactr as actr

# an ungrammatical condition, where the solution matters
attractor_number = "pl"   # cabinet ("sg") or cabinets ("pl")
verb_number = "pl"        # is ("sg") or are ("pl")

actr.chunktype("word", "form category number function")

key = actr.chunkstring(string="""
    isa         word
    form        key
    category    noun
    number      sg
    function    subject
""")

attractor_form = "cabinets" if attractor_number == "pl" else "cabinet"

attractor = actr.chunkstring(string=f"""
    isa         word
    form        {attractor_form}
    category    noun
    number      {attractor_number}
    function    modifier
""")

print(key)
print(attractor)

cues = actr.chunkstring(string=f"""
    isa         word
    category    noun
    function    subject
    number      {verb_number}
""")

print("cues subsume key:      ", cues < key)
print("cues subsume attractor:", cues < attractor)

actr.chunktype("parse", "state cue_function verb_number argument retrieved_function")

starting_goal = actr.chunkstring(string=f"""
    isa             parse
    state           verb
    cue_function    subject
    verb_number     {verb_number}
""")

model = actr.ACTRModel()

model.decmem.add(key)
model.decmem.add(attractor)

model.goal.add(starting_goal)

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

# ===== SOLUTION TO EXERCISE 3 (timing the retrieval) =====

import simpy

# a fresh copy of the model, as in the notebook
fresh = actr.ACTRModel()
fresh.decmem.add(key)
fresh.decmem.add(attractor)
fresh.goal.add(starting_goal)
for name, rule in model.productions.items():
    fresh.productions[name] = rule

sim = fresh.simulation(gui=False, trace=False)
start = None
while True:
    try:
        sim.step()
    except simpy.core.EmptySchedule:
        break
    event = sim.current_event
    if event.proc == "retrieval" and event.action == "START RETRIEVAL":
        start = event.time
    if event.proc == "retrieval" and event.action.startswith("RETRIEVED"):
        print("retrieval took", round(event.time - start, 3), "s:", event.action)

# A successful retrieval takes 0 s and a failed one 0.05 s: without the subsymbolic
# part, there are no activations, so retrieval time does not depend on the chunks.

# ===== END OF SOLUTION TO EXERCISE 3 =====

# ===== SOLUTION TO EXERCISE 4 (the two rules below) =====

# after a failed retrieval: try again, with only the cue "subject"
# (same name as the rule above, so it replaces it)
model.productionstring(name="retrieval failed", string="""
    =g>
    isa             parse
    state           retrieving
    cue_function    =c
    ?retrieval>
    state           error
    ==>
    =g>
    isa             parse
    state           retrieving_again
    +retrieval>
    isa             word
    category        noun
    function        =c
""")

# the subject's number differs from the verb's number (~=n: "not the value of n")
model.productionstring(name="agreement violation", string="""
    =g>
    isa             parse
    state           retrieving_again
    verb_number     =n
    =retrieval>
    isa             word
    form            =form
    function        =func
    number          ~=n
    ==>
    =g>
    isa             parse
    state           agreement_violation
    argument        =form
    retrieved_function        =func
""")

# ===== END OF SOLUTION TO EXERCISE 4 =====
#
# ===== END OF SOLUTION TO EXERCISE 4 =====
# alternative solution
#
model.productionstring(name="retrieve subject: retry", string="""
    =g>
    isa             parse
    state           failed
    cue_function    =c
    ==>
    +retrieval>
    isa             word
    category        noun
    function        =c
    =g>
    isa parse
    state agreement_check
""");

model.productionstring(name="agreement violation", string="""
    =g>
    isa             parse
    state           agreement_check
    verb_number    =c
    ?retrieval>
    state free
    =retrieval>
    isa             word
    number ~=c
    ==>
    =g>
    isa             parse
    state agreement_violation
""");
sim = model.simulation(gui=False)
sim.run(1)

print(model.goal)
