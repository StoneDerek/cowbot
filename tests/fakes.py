"""Stand-ins for the network services. Everything else in the tests is real."""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from cowbot.rag import Answer


class FakeChat(BaseChatModel):
    """Replies with `reply`, or raises it if it is an exception. Records what it was sent."""

    reply: object = "ok"
    prompts: list[list[BaseMessage]] = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.prompts.append(messages)
        if isinstance(self.reply, Exception):
            raise self.reply
        return ChatResult(generations=[ChatGeneration(message=AIMessage(self.reply))])

    @property
    def _llm_type(self):
        return "fake"


class FakeLocalCheck:
    """A local check that gives a fixed result, or raises it if it is an exception."""

    def __init__(self, result=True):
        self.result = result
        self.seen = []

    def is_safe(self, text):
        self.seen.append(text)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class ScriptedBot:
    """Gives the listed answers in order, then repeats questions back. Records what it got."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def ask(self, question, history):
        self.asked.append((question, list(history)))
        answer = self.answers.pop(0) if self.answers else Answer("ok", f"re: {question}")
        if isinstance(answer, Exception):
            raise answer
        return answer
