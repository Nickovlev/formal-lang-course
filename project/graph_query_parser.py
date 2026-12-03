from antlr4 import (
    CommonTokenStream,
    InputStream,
    ParserRuleContext,
    ParseTreeListener,
    ParseTreeWalker,
    TerminalNode,
)
from antlr4.error.ErrorListener import ErrorListener

from project._generated.GraphQueryLexer import GraphQueryLexer
from project._generated.GraphQueryParser import GraphQueryParser


class _SyntaxErrors(ErrorListener):
    def __init__(self):
        self.found = False

    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e):
        self.found = True


def program_to_tree(program: str) -> tuple[ParserRuleContext, bool]:
    errors = _SyntaxErrors()
    lexer = GraphQueryLexer(InputStream(program))
    lexer.removeErrorListeners()
    lexer.addErrorListener(errors)

    parser = GraphQueryParser(CommonTokenStream(lexer))
    parser.removeErrorListeners()
    parser.addErrorListener(errors)

    tree = parser.prog()
    return tree, not errors.found


class _NodeCounter(ParseTreeListener):
    def __init__(self):
        self.count = 0

    def enterEveryRule(self, ctx: ParserRuleContext):
        self.count += 1

    def visitTerminal(self, node: TerminalNode):
        self.count += 1

    def visitErrorNode(self, node: TerminalNode):
        self.count += 1


def nodes_count(tree: ParserRuleContext) -> int:
    listener = _NodeCounter()
    ParseTreeWalker.DEFAULT.walk(listener, tree)
    return listener.count


class _ProgramText(ParseTreeListener):
    def __init__(self, start: int):
        self.offset = start
        self.parts: list[str] = []

    def visitTerminal(self, node: TerminalNode):
        token = node.getSymbol()
        if token.tokenIndex == -1:
            return

        source = token.getInputStream()
        self.parts.append(source.getText(self.offset, token.stop))
        self.offset = token.stop + 1

    def visitErrorNode(self, node: TerminalNode):
        self.visitTerminal(node)


def tree_to_program(tree: ParserRuleContext) -> str:
    start = 0 if isinstance(tree, GraphQueryParser.ProgContext) else tree.start.start
    listener = _ProgramText(start)
    ParseTreeWalker.DEFAULT.walk(listener, tree)
    return "".join(listener.parts)
