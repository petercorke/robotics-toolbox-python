"""SymPy printers for scalar expressions in generated C and C++."""

import re

import sympy as sp
from sympy.printing.c import C99CodePrinter
from sympy.printing.cxx import CXX17CodePrinter


def _group_products(text: str) -> str:
    """
    Make the precedence of products within sums explicit (MISRA C:2025, Rule 12.1).

    :param text: a scalar expression printed by SymPy
    :returns: the same expression with explicit grouping

    Unary minus binds more tightly than multiplication. The rule does not
    require extra parentheses for unary minus or for equal precedence. For
    readability, show the existing C grouping: ``-a*b`` starts with ``(-a)``,
    and ``b*c/d/e`` groups from the left. Work on the printed expression so
    that a denominator already printed as ``(d*e)`` stays together.
    """
    # Leave comparisons, statements and other non-arithmetic output alone.
    if re.search(r"[^\w.(),+*/: -]", text):
        return text

    # SymPy spaces binary + and - in sums, but not unary signs or exponents.
    tokens = iter(re.split(r"([()*/]|, | [+-] )", text))

    def expression() -> str:
        parts: list[str] = []
        product = ""
        while True:
            factor = next(tokens)
            op = next(tokens, "")
            while op == "(":
                # A parenthesised factor or the arguments of a function call.
                factor += "(" + expression() + ")" + next(tokens)
                op = next(tokens, "")

            if product:
                factor = product + factor
                if op != ")" or parts:  # avoid doubling existing parentheses
                    factor = f"({factor})"
            if op in ("*", "/"):
                if factor.startswith("-"):
                    factor = f"({factor})"
                product = factor + op
            elif op in ("", ")"):
                return "".join(parts) + factor
            else:
                parts.extend((factor, op))
                product = ""

    return expression()


class CPrinter(C99CodePrinter):
    """Print a scalar C99 expression with explicit product grouping."""

    def doprint(self, expr: sp.Expr, assign_to: str | None = None) -> str:
        return _group_products(super().doprint(expr, assign_to))


class CxxPrinter(CXX17CodePrinter):
    """Print a scalar C++17 expression with explicit product grouping."""

    def doprint(self, expr: sp.Expr, assign_to: str | None = None) -> str:
        return _group_products(super().doprint(expr, assign_to))
