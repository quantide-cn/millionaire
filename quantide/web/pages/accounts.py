"""账号管理页面"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, cast

from fasthtml.common import *
from fasthtml.common import (
    A,
    Div,
    Input,
    Li,
    P,
    Script,
    Span,
    Ul,
    to_xml,
)
from loguru import logger
from monsterui.all import *
from monsterui.all import (
    H1,
    H2,
    H3,
    Button,
    Form,
    UkIcon,
)
from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse

from quantide.config.features import supports_live_trading
from quantide.core.enums import BrokerKind
from quantide.core.ports.broker import BrokerPort
from quantide.core.ports.market_data import MarketDataPort
from quantide.core.runtime.registration import register_port_backed_broker
from quantide.data.sqlite import db
from quantide.service import sim_accounts as sim_accounts_service
from quantide.service.registry import BrokerRegistry
from quantide.service.sim_broker import PaperBroker
from quantide.web.application import fast_app
from quantide.web.components.navigation import SystemBreadcrumb
from quantide.web.layouts.main import MainLayout
from quantide.web.layouts.response import page_document
from quantide.web.pages.system._flash import flash_banner
from quantide.web.session_data import SessionData
from quantide.web.theme import AppTheme

accounts_app, rt = fast_app(hdrs=AppTheme.headers())


def _account_capital_values(
    broker: object | None, principal: float, total: float
) -> tuple[float, float]:
    """Account capital values."""
    if broker:
        # QMTBroker 使用 asset 属性
        asset = getattr(broker, "asset", None)
        if asset:
            total = float(getattr(asset, "total", 0) or 0)
            principal = float(getattr(asset, "principal", 0) or 0)
    return principal, total


def _get_registry(req: Request) -> BrokerRegistry | None:
    return req.scope.get("registry")


def _get_runtime(req: Request) -> Any:
    app = getattr(req, "app", None)
    state = getattr(app, "state", None)
    return getattr(state, "runtime", None)


def _get_adapters(req: Request) -> Any:
    runtime = _get_runtime(req)
    return getattr(runtime, "adapters", None) if runtime is not None else None


def _get_market_data(req: Request) -> MarketDataPort | None:
    runtime = _get_runtime(req)
    if runtime is None:
        return None
    return cast(MarketDataPort | None, getattr(runtime, "market_data", None))


def _is_htmx_request(req: Request) -> bool:
    headers = getattr(req, "headers", None) or {}
    return str(headers.get("HX-Request", headers.get("hx-request", ""))).lower() == "true"


def LiveAccountCard(account: dict[str, Any], is_active: bool = False) -> Any:
    """实盘账号卡片"""
    status_color = (
        "bg-green-100 text-green-700" if account.get("status") else "bg-gray-100 text-gray-500"
    )
    status_text = "已连接" if account.get("status") else "未连接"

    return Div(
        Div(
            Div(
                Div(
                    UkIcon("credit-card", size=24, cls="text-gray-500"),
                    cls="h-12 w-12 rounded-full bg-gray-100 flex items-center justify-center",
                ),
                Div(
                    Div(
                        Span("★", cls="text-[#e41815] mr-1") if is_active else "",
                        Span(account.get("name", ""), cls="font-medium text-gray-900"),
                        cls="flex items-center",
                    ),
                    Div(f"ID: {account.get('id', '')[:16]}...", cls="text-sm text-gray-500"),
                    cls="ml-4",
                ),
                cls="flex items-center",
            ),
            Div(
                Div(
                    Div("创建时间", cls="text-xs text-gray-500"),
                    Div(account.get("created_at", "未知"), cls="text-sm text-gray-900"),
                    cls="text-right mr-4",
                ),
                Div(
                    status_text,
                    cls=f"px-3 py-1 rounded-full text-sm {status_color}",
                ),
                Button(
                    "删除",
                    cls=("q-btn q-btn--sm q-btn--ghost ml-2"),
                    hx_delete=f"/system/accounts/live/{account.get('id')}",
                    hx_confirm="确定要删除此账号吗？",
                    hx_target="#live-accounts-list",
                ),
                Button(
                    "刷新",
                    cls=("q-btn q-btn--sm q-btn--ghost ml-2"),
                    hx_post=f"/system/accounts/live/{account.get('id')}/refresh",
                    hx_target="#live-accounts-list",
                ),
                cls="flex items-center",
            ),
            cls="flex items-center justify-between p-4 border border-gray-200 rounded-lg",
        ),
        cls="mb-3",
    )


def _sim_delete_controls(account: dict[str, Any]) -> list[Any]:
    """Render delete controls for a simulation account, disabling protected ones."""
    account_id = str(account.get("id") or "")
    block_reason = str(account.get("delete_block_reason") or "")
    if block_reason:
        return [
            Button(
                "删除",
                type="button",
                disabled=True,
                title=block_reason,
                cls="q-btn q-btn--sm q-btn--ghost text-gray-400 cursor-not-allowed ml-2",
            )
        ]
    return [
        Button(
            "删除",
            type="button",
            cls=("q-btn q-btn--sm q-btn--ghost ml-2"),
            onclick=(
                f"document.getElementById('delete-dialog-{account_id}').classList.remove('hidden')"
            ),
        ),
        ConfirmDialogModal(
            dialog_id=f"delete-dialog-{account_id}",
            title="删除账户",
            message=f'确定要删除账户 "{account.get("name")}" 吗？此操作不可恢复。',
            confirm_url=f"/system/accounts/sim/{account_id}/delete",
        ),
    ]


def _sim_reset_controls(account: dict[str, Any]) -> list[Any]:
    """Render reset controls only when the underlying broker explicitly supports reset."""
    if not account.get("supports_reset", False):
        return []
    account_id = str(account.get("id") or "")
    return [
        Button(
            "重置",
            type="button",
            cls=("q-btn q-btn--sm q-btn--ghost ml-2"),
            onclick=(
                f"document.getElementById('reset-dialog-{account_id}').classList.remove('hidden')"
            ),
        ),
        ConfirmDialogModal(
            dialog_id=f"reset-dialog-{account_id}",
            title="重置账户",
            message=f'确定要重置账户 "{account.get("name")}" 吗？这将清空所有持仓和订单。',
            confirm_url=f"/system/accounts/sim/{account_id}/reset",
        ),
    ]


def _sim_protection_badge(account: dict[str, Any]) -> Any:
    """Render a compact status badge when an account is protected from deletion."""
    reason = str(account.get("delete_block_reason") or "")
    if not reason:
        return None
    code = str(account.get("delete_block_code") or "")
    label = "运行中" if code == "running" else "受保护"
    badge_cls = (
        "ml-2 px-2 py-0.5 rounded-full text-xs bg-green-100 text-green-700"
        if code == "running"
        else "ml-2 px-2 py-0.5 rounded-full text-xs bg-gray-100 text-gray-600"
    )
    return Span(label, title=reason, cls=badge_cls)


def SimAccountCard(account: dict[str, Any], is_active: bool = False) -> Any:
    """仿真账号卡片"""
    total = account.get("total", 0)
    principal = account.get("principal", 0)
    pnl = total - principal
    pnl_color = "text-green-600" if pnl >= 0 else "text-red-600"

    return Div(
        Div(
            Div(
                Div(
                    UkIcon("bar-chart-2", size=24, cls="text-[#e41815]"),
                    cls="h-12 w-12 rounded-full bg-[#fff3f2] flex items-center justify-center",
                ),
                Div(
                    Div(
                        Span("★", cls="text-[#e41815] mr-1") if is_active else "",
                        Span(account.get("name", ""), cls="font-medium text-gray-900"),
                        _sim_protection_badge(account),
                        cls="flex items-center",
                    ),
                    Div(
                        f"创建时间: {account.get('created_at', '未知')}",
                        cls="text-sm text-gray-500",
                    ),
                    cls="ml-4",
                ),
                cls="flex items-center",
            ),
            Div(
                Div(
                    Div("初始资金", cls="text-xs text-gray-500"),
                    Div(f"{principal / 10000:.2f}万", cls="text-sm font-medium text-gray-900"),
                    cls="text-right mr-6",
                ),
                Div(
                    Div("当前资金", cls="text-xs text-gray-500"),
                    Div(f"{total / 10000:.2f}万", cls=f"text-sm font-medium {pnl_color}"),
                    cls="text-right mr-6",
                ),
                A(
                    "收益归因",
                    href=f"/attribution/{account.get('id')}",
                    cls="q-btn q-btn--sm q-btn--ghost ml-2",
                ),
                *_sim_delete_controls(account),
                *_sim_reset_controls(account),
                cls="flex items-center",
            ),
            cls="flex items-center justify-between p-4 border border-gray-200 rounded-lg",
        ),
        cls="mb-3",
    )


def ConfirmDialogModal(
    dialog_id: str, title: str, message: str, confirm_url: str, confirm_method: str = "POST"
) -> Any:
    """确认对话框组件"""
    return Div(
        Div(
            H3(title, cls="text-lg font-semibold text-gray-900 mb-2"),
            P(message, cls="text-sm text-gray-600 mb-4"),
            Div(
                Form(
                    Button(
                        "确定",
                        type="submit",
                        cls="q-btn q-btn--danger",
                    ),
                    action=confirm_url,
                    method=confirm_method,
                    cls="inline",
                ),
                Button(
                    "取消",
                    type="button",
                    onclick=f"document.getElementById('{dialog_id}').classList.add('hidden')",
                    cls="q-btn ml-2",
                ),
                cls="flex justify-end",
            ),
            cls="bg-white p-6 rounded-lg shadow-lg max-w-md w-full",
        ),
        id=dialog_id,
        cls="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50 hidden",
    )


def _account_feedback_banners(
    *,
    success_message: str | None = None,
    error_message: str | None = None,
    failure_details: list[str] | None = None,
) -> list[Any]:
    """Render inline success and failure feedback banners for account operations."""
    banners: list[Any] = []
    if success_message:
        banners.append(flash_banner(success_message, "success"))
    if error_message or failure_details:
        items = [Li(detail, cls="ml-4 list-disc") for detail in (failure_details or [])]
        banners.append(
            Div(
                P(error_message, cls="font-medium") if error_message else None,
                Ul(*items, cls="mt-2 space-y-1") if items else None,
                id="account-operation-alert",
                role="alert",
                cls=(
                    "mb-4 rounded-lg border px-4 py-3 text-sm bg-red-50 border-red-200 text-red-700"
                ),
            )
        )
    return banners


def AccountsPage(
    live_accounts: list[dict[str, Any]],
    sim_accounts: list[dict[str, Any]],
    active_kind: str = "",
    active_id: str = "",
    show_create_modal: bool = False,
    *,
    success_message: str | None = None,
    error_message: str | None = None,
    failure_details: list[str] | None = None,
) -> Any:
    """账号管理页面主内容"""
    # 弹窗显示脚本
    modal_script = Script(
        """
        document.addEventListener('DOMContentLoaded', function() {
            var modal = document.getElementById('create-sim-modal');
            if (modal && %s) {
                modal.classList.remove('hidden');
            }
        });
    """
        % ("true" if show_create_modal else "false")
    )

    return Div(
        modal_script,
        # 面包屑导航
        SystemBreadcrumb("账号管理"),
        # 页面标题
        Div(
            H1("账号管理", cls="text-2xl font-bold text-gray-900"),
            P(
                "管理您的实盘账户和模拟交易账户"
                if supports_live_trading()
                else "管理您的模拟交易账户",
                cls="text-sm text-gray-600 mt-1",
            ),
            cls="mb-6",
        ),
        *_account_feedback_banners(
            success_message=success_message,
            error_message=error_message,
            failure_details=failure_details,
        ),
        # 实盘账户区域（仅私有版；CE 不展示任何实盘账户控件）
        Div(
            Div(
                H2("实盘账户", cls="text-lg font-semibold text-gray-900"),
                cls="px-6 py-4 border-b border-gray-200",
            ),
            Div(
                Div(
                    *[
                        LiveAccountCard(
                            a, is_active=(active_kind == a.get("kind") and active_id == a.get("id"))
                        )
                        for a in live_accounts
                    ],
                    id="live-accounts-list",
                )
                if live_accounts
                else P("暂无实盘账户", cls="text-gray-500 italic py-4"),
                # 配置新账户按钮
                Div(
                    A(
                        UkIcon("plus", size=16),
                        " 配置新实盘账户",
                        href="#",
                        cls=(
                            "flex items-center space-x-2 px-4 py-2 text-sm text-gray-600 "
                            "border border-dashed border-gray-300 rounded-lg "
                            "hover:bg-gray-50 hover:border-gray-400"
                        ),
                    ),
                    cls="mt-4",
                ),
                cls="p-6",
            ),
            cls="bg-white rounded-lg shadow mb-6",
        )
        if supports_live_trading()
        else None,
        # 模拟交易账户区域
        Div(
            Div(
                H2("模拟交易账户", cls="text-lg font-semibold text-gray-900"),
                Button(
                    "删除空闲无历史账户",
                    type="button",
                    cls=("q-btn q-btn--sm q-btn--ghost"),
                    onclick="document.getElementById('delete-all-dialog').classList.remove('hidden')",
                )
                if any(not a.get("delete_block_reason") for a in sim_accounts)
                else None,
                ConfirmDialogModal(
                    dialog_id="delete-all-dialog",
                    title="删除空闲无历史账户",
                    message=(
                        "确定要清空所有空闲且无历史记录的模拟交易账户吗？"
                        "运行中、已关联策略或含持仓/交易历史的账户将被保护并保留。"
                    ),
                    confirm_url="/system/accounts/sim/all/delete",
                ),
                cls="px-6 py-4 border-b border-gray-200 flex items-center justify-between",
            ),
            Div(
                Div(
                    *[
                        SimAccountCard(
                            a, is_active=(active_kind == a.get("kind") and active_id == a.get("id"))
                        )
                        for a in sim_accounts
                    ],
                    id="sim-accounts-list",
                )
                if sim_accounts
                else P("暂无模拟交易账户", cls="text-gray-500 italic py-4"),
                # 新建模拟交易账户按钮
                Div(
                    Button(
                        UkIcon("plus", size=16),
                        " 新建模拟交易账户",
                        type="button",
                        onclick="document.getElementById('create-sim-modal').classList.remove('hidden')",
                        cls=("q-btn q-btn--primary flex items-center space-x-2"),
                    ),
                    cls="mt-4",
                ),
                # 创建模拟交易账户弹窗
                CreateSimAccountForm(),
                cls="p-6",
            ),
            cls="bg-white rounded-lg shadow",
        ),
        cls="space-y-6",
    )


def _build_accounts_page(
    request: Request,
    *,
    success_message: str | None = None,
    error_message: str | None = None,
    failure_details: list[str] | None = None,
) -> Any:
    """Build the accounts page body from request session and registry state."""
    session = request.scope.get("session", {})
    reg = _get_registry(request)
    query_params = getattr(request, "query_params", {}) or {}
    return AccountsPage(
        _managed_accounts(reg, BrokerKind.QMT) if supports_live_trading() else [],
        _managed_accounts(reg, BrokerKind.SIMULATION),
        session.get("active_account_kind", ""),
        session.get("active_account_id", ""),
        query_params.get("create_sim") == "1",
        success_message=success_message,
        error_message=error_message,
        failure_details=failure_details,
    )


def _render_accounts_view(
    request: Request,
    *,
    success_message: str | None = None,
    error_message: str | None = None,
    failure_details: list[str] | None = None,
    status_code: int = 200,
) -> Any:
    """Render the accounts management page, preserving an explicit HTTP status on errors."""
    session = request.scope.get("session", {})
    layout = MainLayout(title="账号管理", user=session.get("auth"))
    layout.header_active = "系统维护"
    layout.set_sidebar_active("/system/accounts")
    layout.set_main_block(
        lambda: _build_accounts_page(
            request,
            success_message=success_message,
            error_message=error_message,
            failure_details=failure_details,
        )
    )
    rendered = layout.render(request)
    if status_code == 200:
        return rendered
    html = (
        to_xml(rendered)
        if _is_htmx_request(request)
        else to_xml(page_document(rendered, title="账号管理"))
    )
    return HTMLResponse(html, status_code=status_code)


def accounts_list(request: Request) -> Any:
    """账号管理主页面"""
    return _render_accounts_view(request)


@rt("/")
def accounts_index(request: Request) -> Any:
    """账号管理主页面 - 根路径"""
    return accounts_list(request)


@rt("/live/{account_id}", methods=["DELETE"])
def delete_live_account(req: Request, account_id: str) -> Any:
    """删除实盘账号"""
    # TODO: 实现删除逻辑
    return Div("实盘账号删除功能待实现", cls="text-gray-500 p-4")


@rt("/live/{account_id}/refresh", methods=["POST"])
def refresh_live_account(req: Request, account_id: str) -> Any:
    """刷新实盘账号状态"""
    # TODO: 实现刷新逻辑
    return Div("实盘账号刷新功能待实现", cls="text-gray-500 p-4")


def _auto_select_latest_account(
    reg: BrokerRegistry | None, session: SessionData
) -> dict[str, Any] | None:
    """自动选择最新的账户作为活动账户"""
    if not reg:
        return None

    sim_accounts: list[dict[str, str]] = []
    for info in reg.list_by_kind(BrokerKind.SIMULATION):
        account_id = str(info.get("id") or "")
        if not account_id:
            continue
        pf = db.get_portfolio(account_id) if db.is_ready else None
        sim_accounts.append(
            {
                "id": account_id,
                "kind": BrokerKind.SIMULATION.value,
                "start": str(pf.start) if pf and pf.start else "",
            }
        )

    if sim_accounts:
        sim_accounts.sort(key=lambda item: item["start"], reverse=True)
        latest = sim_accounts[0]
        session["active_account_kind"] = latest["kind"]
        session["active_account_id"] = latest["id"]
        return latest

    # 没有模拟账户，私有版才回退到实盘账户
    live_accounts = reg.list_by_kind(BrokerKind.QMT) if supports_live_trading() else []
    if live_accounts:
        live = live_accounts[0]
        session["active_account_kind"] = BrokerKind.QMT.value
        session["active_account_id"] = str(live.get("id") or "")
        return {"id": live.get("id"), "kind": BrokerKind.QMT.value}

    # 没有任何账户
    session["active_account_kind"] = ""
    session["active_account_id"] = ""
    return None


@rt("/sim/all/delete", methods=["POST"])
def delete_all_sim_accounts(req: Request) -> Any:
    """清空所有空闲且无历史记录的仿真账号，并逐账户汇报失败原因。"""
    logger.info("DELETE ALL request received")

    reg = _get_registry(req)
    session = req.scope.get("session", {})
    result = sim_accounts_service.delete_all_sim_accounts(
        registry=reg,
        adapters=_get_adapters(req),
        store=db,
    )

    active_kind = session.get("active_account_kind", "")
    active_id = session.get("active_account_id", "")
    if active_kind == BrokerKind.SIMULATION.value and active_id in result.deleted_ids:
        _auto_select_latest_account(reg, session)

    if not result.failed:
        logger.info("Deleted {} simulation accounts", len(result.deleted))
        return RedirectResponse(url="/system/accounts", status_code=303)

    success_message: str | None = None
    if result.deleted:
        removed_names = "、".join(
            f"{item.account_name}（{item.account_id}）" for item in result.deleted
        )
        success_message = f"已删除 {len(result.deleted)} 个空闲仿真账户：{removed_names}"
    failure_details = [
        f"{item.account_name}（{item.account_id}）：{item.reason}"
        if item.account_id
        else item.reason
        for item in result.failed
    ]
    return _render_accounts_view(
        req,
        success_message=success_message,
        error_message=f"以下 {len(result.failed)} 个仿真账户未能删除：",
        failure_details=failure_details,
        status_code=result.http_status,
    )


@rt("/sim/{account_id}/delete", methods=["POST"])
def delete_sim_account(req: Request, account_id: str) -> Any:
    """删除仿真账号（仅允许删除空闲且无历史记录的账户）。"""
    logger.info("DELETE request received for account: {}", account_id)

    reg = _get_registry(req)
    session = req.scope.get("session", {})
    active_kind = session.get("active_account_kind", "")
    active_id = session.get("active_account_id", "")

    result = sim_accounts_service.delete_sim_account(
        account_id,
        registry=reg,
        adapters=_get_adapters(req),
        store=db,
    )
    if not result.deleted:
        return _render_accounts_view(
            req,
            error_message=(
                f"无法删除账户「{result.account_name}」（{account_id}）：{result.reason}"
            ),
            status_code=result.http_status,
        )

    if active_kind == BrokerKind.SIMULATION.value and active_id == account_id:
        _auto_select_latest_account(reg, session)

    return RedirectResponse(url="/system/accounts", status_code=303)


@rt("/sim/{account_id}/reset", methods=["POST"])
def reset_sim_account(req: Request, account_id: str) -> Any:
    """重置仿真账号；不支持重置的 broker 显式拒绝。"""
    logger.info("RESET request received for account: {}", account_id)

    reg = _get_registry(req)
    result = sim_accounts_service.reset_sim_account(account_id, registry=reg)
    if not result.reset:
        return _render_accounts_view(
            req,
            error_message=result.reason,
            status_code=result.status_code,
        )

    return RedirectResponse(url="/system/accounts", status_code=303)


def CreateSimAccountForm() -> Any:
    """创建模拟交易账户表单"""
    return Div(
        Div(
            H3("新建模拟交易账户", cls="text-lg font-semibold text-gray-900 mb-4"),
            Form(
                Div(
                    Span("账户名称", cls="block text-sm text-gray-700 mb-1"),
                    Input(
                        type="text",
                        name="name",
                        placeholder="例如：模拟账户A",
                        required=True,
                        cls=(
                            "w-full px-3 py-2 border border-gray-300 rounded-lg "
                            "focus:ring-2 focus:ring-[#e41815]/20"
                        ),
                    ),
                    cls="mb-4",
                ),
                Div(
                    Span("初始资金（万元）", cls="block text-sm text-gray-700 mb-1"),
                    Input(
                        type="text",
                        name="principal",
                        value="100",
                        required=True,
                        cls=(
                            "w-full px-3 py-2 border border-gray-300 rounded-lg "
                            "focus:ring-2 focus:ring-[#e41815]/20"
                        ),
                    ),
                    cls="mb-4",
                ),
                Div(
                    Button(
                        "创建",
                        type="submit",
                        cls="px-4 py-2 bg-[#e41815] text-white rounded-lg hover:bg-[#c91412]",
                    ),
                    Button(
                        "取消",
                        type="button",
                        onclick="document.getElementById('create-sim-modal').classList.add('hidden')",
                        cls=(
                            "ml-2 px-4 py-2 border border-gray-300 text-gray-700 "
                            "rounded-lg hover:bg-gray-50"
                        ),
                    ),
                    cls="flex justify-end",
                ),
                method="POST",
                action="/system/accounts/sim/create",
                hx_post="/system/accounts/sim/create",
                hx_target="#sim-accounts-list",
                hx_swap="outerHTML",
                cls="space-y-4",
            ),
            cls="bg-white p-6 rounded-lg shadow-lg max-w-md w-full",
        ),
        id="create-sim-modal",
        cls="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50 hidden",
    )


def _get_sim_accounts_list(
    reg: BrokerRegistry | None, active_kind: str = "", active_id: str = ""
) -> Any:
    """获取模拟交易账户列表HTML"""
    sim_accounts = _managed_accounts(reg, BrokerKind.SIMULATION)

    return Div(
        Div(
            *[
                SimAccountCard(
                    a, is_active=(active_kind == a.get("kind") and active_id == a.get("id"))
                )
                for a in sim_accounts
            ],
            id="sim-accounts-list",
        )
        if sim_accounts
        else P("暂无模拟交易账户", cls="text-gray-500 italic py-4"),
        # 新建模拟交易账户按钮
        Div(
            Button(
                UkIcon("plus", size=16),
                " 新建模拟交易账户",
                type="button",
                onclick="document.getElementById('create-sim-modal').classList.remove('hidden')",
                cls=(
                    "flex items-center space-x-2 px-4 py-2 text-sm text-gray-600 border "
                    "border-dashed border-gray-300 rounded-lg hover:bg-gray-50 "
                    "hover:border-gray-400"
                ),
            ),
            cls="mt-4",
        ),
        # 创建模拟交易账户弹窗
        CreateSimAccountForm(),
    )


@rt("/sim/create", methods=["POST"])
async def create_sim_account(req: Request) -> Any:
    """创建模拟交易账户"""
    reg = _get_registry(req)
    if not reg:
        return Div("系统错误：无法访问账户注册表", cls="text-red-500 p-4")

    form = await req.form()

    def text_value(value: object, default: str = "") -> str:
        return value if isinstance(value, str) else default

    name = text_value(form.get("name", "")).strip()
    principal_str = text_value(form.get("principal", "100"), "100")

    if not name:
        return Div("账户名称不能为空", cls="text-red-500 p-4")

    # 检查账户名是否已存在
    for info in reg.list_by_kind(BrokerKind.SIMULATION):
        if info.get("name") == name:
            # 名称已存在，重定向到账户列表页面
            return RedirectResponse(url="/system/accounts", status_code=303)

    try:
        principal = float(principal_str) * 10000  # 转换为元
    except ValueError:
        principal = 1000000  # 默认100万

    # 生成唯一ID
    account_id = f"sim_{uuid.uuid4().hex[:8]}"

    try:
        market_data = _get_market_data(req)
        # 创建模拟交易账户（使用 create 方法会自动保存到数据库）
        sim_broker = PaperBroker.create(
            portfolio_id=account_id,
            portfolio_name=name,
            principal=principal,
            market_data=market_data,
        )
        runtime = getattr(req.app.state, "runtime", None)
        if runtime is not None:
            port = sim_broker
            register_port_backed_broker(
                registry=runtime.registry,
                adapters=runtime.adapters,
                # PaperBroker's concrete methods do not expose the protocol's extra kwargs.
                port=cast(BrokerPort, port),
                portfolio_id=account_id,
                kind=BrokerKind.SIMULATION,
                portfolio_name=name,
                status=True,
                is_connected=True,
            )
        else:
            reg.register(BrokerKind.SIMULATION, account_id, sim_broker)

        # 设置为活动账户
        session = req.scope.get("session", {})
        session["active_account_kind"] = BrokerKind.SIMULATION.value
        session["active_account_id"] = account_id

        # 创建成功，重定向到账户列表页面
        return RedirectResponse(url="/system/accounts", status_code=303)
    except Exception as e:
        return Div(f"创建失败：{str(e)}", cls="text-red-500 p-4")


def _sim_account_capabilities(
    kind: BrokerKind, account_id: str, broker: object | None
) -> dict[str, Any]:
    """Resolve simulation account reset support and deletion protection metadata."""
    if kind != BrokerKind.SIMULATION:
        return {
            "supports_reset": False,
            "delete_block_code": "",
            "delete_block_reason": "",
        }
    blocker = sim_accounts_service.inspect_sim_account_deletion(account_id, broker=broker, store=db)
    return {
        "supports_reset": sim_accounts_service.supports_account_reset(broker),
        "delete_block_code": blocker[0] if blocker is not None else "",
        "delete_block_reason": blocker[1] if blocker is not None else "",
    }


def _managed_accounts(reg: BrokerRegistry | None, kind: BrokerKind) -> list[dict[str, Any]]:
    """Collect balances and lifecycle capabilities for one account kind."""
    if not reg:
        return []
    accounts = []
    for info in reg.list_by_kind(kind):
        account_id = info.get("id")
        if not account_id:
            continue
        broker = reg.get(kind, account_id)
        principal, total = 0.0, 0.0
        if kind == BrokerKind.QMT:
            principal, total = _account_capital_values(broker, principal, total)
        elif broker:
            principal = getattr(broker, "principal", 0)
            total = getattr(broker, "total_assets", 0)
        accounts.append(
            {
                "id": account_id,
                "name": info.get("name") or account_id,
                "kind": kind.value,
                "status": info.get("status", False),
                "created_at": datetime.now().strftime("%Y-%m-%d"),
                "total": total,
                "principal": principal,
                **_sim_account_capabilities(kind, str(account_id), broker),
            }
        )
    return accounts
