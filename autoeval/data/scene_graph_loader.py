from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SceneNode:
    id: str
    label: str
    type: str
    polarity: str = "NORMAL"
    description: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class SceneEdge:
    id: str
    source: str
    target: str
    relation: str
    polarity: str = "NORMAL"
    description: str = ""


@dataclass
class SceneGraph:
    graph_id: str
    caption: str
    nodes: list[SceneNode]
    edges: list[SceneEdge]
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def node_map(self) -> dict[str, SceneNode]:
        return {node.id: node for node in self.nodes}


def _normalize_polarity(value: str | None) -> str:
    if not value:
        return "NORMAL"
    text = str(value).strip().upper()
    if text in {"NORMAL", "OOD", "ANTIFACT"}:
        return text
    return text or "NORMAL"


def load_scene_graph(path: str | Path) -> SceneGraph:
    file_path = Path(path)
    raw = json.loads(file_path.read_text())
    reasoning = raw.get("reasoning_trace") or {}
    caption = str(reasoning.get("input_caption") or raw.get("caption") or "").strip()
    nodes = [
        SceneNode(
            id=str(item["id"]),
            label=str(item.get("label", "")),
            type=str(item.get("type", "Other")),
            polarity=_normalize_polarity(item.get("polarity")),
            description=str(item.get("description", "")),
            attributes=item.get("attributes") or {},
        )
        for item in raw.get("nodes", [])
    ]
    edges = [
        SceneEdge(
            id=f"e_{index + 1}",
            source=str(item["source"]),
            target=str(item["target"]),
            relation=str(item.get("relation", "related_to")),
            polarity=_normalize_polarity(item.get("polarity")),
            description=str(item.get("description", "")),
        )
        for index, item in enumerate(raw.get("edges", []))
    ]
    return SceneGraph(graph_id=file_path.stem, caption=caption, nodes=nodes, edges=edges, raw=raw)


def _node_line(node: SceneNode) -> str:
    attrs = f" attrs={json.dumps(node.attributes, ensure_ascii=True, sort_keys=True)}" if node.attributes else ""
    return f"- {node.id} | {node.type} | {node.polarity} | {node.label} | {node.description}{attrs}"


def _edge_line(edge: SceneEdge, node_map: dict[str, SceneNode]) -> str:
    source = node_map.get(edge.source)
    target = node_map.get(edge.target)
    source_label = source.label if source else edge.source
    target_label = target.label if target else edge.target
    return f"- {edge.id} | {edge.relation} | {edge.polarity} | {edge.source}:{source_label} -> {edge.target}:{target_label} | {edge.description}"


def scene_graph_prompt_block(scene_graph: SceneGraph) -> str:
    node_lines = "\n".join(_node_line(node) for node in scene_graph.nodes)
    edge_lines = "\n".join(_edge_line(edge, scene_graph.node_map) for edge in scene_graph.edges)
    return f"Caption:\n{scene_graph.caption}\n\nNodes:\n{node_lines}\n\nEdges:\n{edge_lines}"


def scene_graph_focus_block(scene_graph: SceneGraph, graph_refs: list[str]) -> str:
    ref_set = {str(ref).strip() for ref in graph_refs if str(ref).strip()}
    if not ref_set:
        return scene_graph_prompt_block(scene_graph)
    node_map = scene_graph.node_map
    focus_nodes = [node for node in scene_graph.nodes if node.id in ref_set]
    focus_edges = [edge for edge in scene_graph.edges if edge.id in ref_set]
    edge_node_ids = {
        node_id
        for edge in focus_edges
        for node_id in (edge.source, edge.target)
    }
    for node in scene_graph.nodes:
        if node.id in edge_node_ids and node.id not in {item.id for item in focus_nodes}:
            focus_nodes.append(node)
    node_lines = "\n".join(_node_line(node) for node in focus_nodes) or "- none"
    edge_lines = "\n".join(_edge_line(edge, node_map) for edge in focus_edges) or "- none"
    return f"Caption:\n{scene_graph.caption}\n\nFocused Nodes:\n{node_lines}\n\nFocused Edges:\n{edge_lines}"


def scene_graph_counterfactual_focus_block(scene_graph: SceneGraph) -> str:
    reasoning = scene_graph.raw.get("reasoning_trace") or {}
    final_summary = reasoning.get("final_summary") or {}
    non_normal_nodes = [
        _node_line(node)
        for node in scene_graph.nodes
        if str(node.polarity).upper() in {"OOD", "ANTIFACT"}
    ]
    non_normal_edges = [
        _edge_line(edge, scene_graph.node_map)
        for edge in scene_graph.edges
        if str(edge.polarity).upper() in {"OOD", "ANTIFACT"}
    ]
    summary_lines: list[str] = []
    if final_summary.get("final_interpretation"):
        summary_lines.append(f"- final_interpretation: {final_summary['final_interpretation']}")
    ambiguities = final_summary.get("unresolved_ambiguities") or []
    if ambiguities:
        summary_lines.append(f"- unresolved_ambiguities: {ambiguities}")
    faithfulness_status = final_summary.get("faithfulness_status")
    if faithfulness_status:
        summary_lines.append(f"- faithfulness_status: {faithfulness_status}")
    if not summary_lines:
        summary_lines.append("- none")
    node_lines = "\n".join(non_normal_nodes) or "- none"
    edge_lines = "\n".join(non_normal_edges) or "- none"
    return (
        "Counterfactual / exact-clause focus:\n"
        f"Reasoning summary:\n{chr(10).join(summary_lines)}\n\n"
        f"Non-normal nodes:\n{node_lines}\n\n"
        f"Non-normal edges:\n{edge_lines}"
    )
