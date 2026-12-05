"""测试里读取界面结果表格的辅助函数。

变异运行器只把用例调用阶段的 AssertionError 算作检出。界面代码在变异体下可能返回 None
（当前不在区域页、这一格没有内容），测试代码接着取属性抛出的是 AttributeError，运行器按
基础设施错误中止整轮。读取一律经过这里：没有当前表格、没有这一格，都是断言失败。
"""
from contracts import call, require


def current_table(window):
    """当前页的结果表格；停在区域页之外时是断言失败。"""
    table = call(window.current_table)
    require(table is not None, "当前页应有结果表格")
    return table


def cell(table, row, column):
    """表格某一格的单元格；这一格没有内容时是断言失败。"""
    require(table is not None, "应有结果表格")
    item = call(table.item, row, column)
    require(item is not None, f"结果表第 {row + 1} 行第 {column + 1} 列应有单元格")
    return item


def cell_text(table, row, column):
    """表格某一格的文字。"""
    return call(cell(table, row, column).text)


def header_text(table, column):
    """表头某一列的文字。"""
    require(table is not None, "应有结果表格")
    item = call(table.horizontalHeaderItem, column)
    require(item is not None, f"结果表第 {column + 1} 列应有表头")
    return call(item.text)
