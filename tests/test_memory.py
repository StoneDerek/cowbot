from cowbot.memory import Conversations, StoredTurn


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def turn(n):
    return StoredTurn(str(n), "answer", [])


def test_keeps_the_last_five_turns_and_separates_sessions():
    memory = Conversations()
    for n in range(7):
        memory.add("a", turn(n))
    assert [t.question for t in memory.get("a")] == ["2", "3", "4", "5", "6"]
    assert memory.get("b") == []


def test_forgets_after_an_idle_hour():
    clock = Clock()
    memory = Conversations(clock=clock)
    memory.add("a", turn(1))
    clock.now = 3600
    assert len(memory.get("a")) == 1
    clock.now += 3601
    assert memory.get("a") == []


def test_other_idle_sessions_are_dropped():
    clock = Clock()
    memory = Conversations(clock=clock)
    memory.add("a", turn(1))
    clock.now = 3601
    memory.add("b", turn(2))
    assert len(memory) == 1


def test_clear_only_affects_one_session():
    memory = Conversations()
    memory.add("a", turn(1))
    memory.add("b", turn(2))
    memory.clear("a")
    assert memory.get("a") == [] and len(memory.get("b")) == 1


def test_changing_the_returned_list_does_not_change_memory():
    memory = Conversations()
    memory.add("a", turn(1))
    memory.get("a").clear()
    assert len(memory.get("a")) == 1
