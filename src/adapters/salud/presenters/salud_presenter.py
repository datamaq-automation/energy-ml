"""src/adapters/salud/presenters/salud_presenter.py — Formatea el informe clínico de salud."""

from __future__ import annotations

from src.application.salud.dtos.analizar_diabetes_response import AnalizarDiabetesResponse


class SaludPresenter:
    """Convierte AnalizarDiabetesResponse en líneas legibles con descargo clínico."""

    def presentar(self, respuesta: AnalizarDiabetesResponse) -> list[str]:
        """Devuelve resumen de faltantes, Tarea A, Tarea B, Tarea C y gráficos."""
        lineas = [
            f"Informe {respuesta.id_informe}: {respuesta.pacientes} pacientes "
            "(cohorte mujeres Pima >= 21 años; uso educativo, NO es diagnóstico médico)."
        ]
        lineas += [
            f"Faltantes {f.columna}: antes={f.faltantes_antes} ({f.porcentaje_antes:.2f}%) "
            f"| después={f.faltantes_despues} ({f.porcentaje_despues:.2f}%) "
            f"| mediana={f.mediana_imputada:.2f}"
            for f in respuesta.faltantes
        ]
        lineas += [
            f"K-Means k={m.k}: inercia={m.inertia:.2f} | silueta={m.silhouette:.4f}"
            for m in respuesta.metricas_k
        ]
        lineas.append(f"Mejor k seleccionado (silueta): k={respuesta.best_k}")
        lineas += [
            f"Cluster {p.cluster_id} (n={p.patient_count}): {p.clinical_description} "
            f"| Glucosa={p.glucose_mean:.1f} | BMI={p.bmi_mean:.1f} | Edad={p.age_mean:.1f} "
            f"| Diabetes post-hoc={p.diabetes_rate * 100:.1f}%"
            for p in respuesta.perfiles
        ]
        for m in respuesta.modelos:
            lineas.append(
                f"[Tarea B p=0.5] {m.model_name} (Glucose={m.includes_glucose}, "
                f"depth={m.selected_depth}) -> Acc={m.accuracy:.4f} | PR-AUC={m.pr_auc:.4f} "
                f"| Prec={m.precision:.4f} | Rec={m.recall:.4f} | F1={m.f1:.4f} "
                f"| CM={m.confusion_matrix}"
            )
            lineas += [
                f"  [Tarea C {esc.nombre}] p*={esc.umbral_optimo:.3f} -> "
                f"Prec={esc.precision:.4f} | Rec={esc.recall:.4f} | F1={esc.f1:.4f} "
                f"| Costo_test={esc.costo_total_test:.1f} (vs p=0.5: {esc.costo_umbral_05_test:.1f}) "
                f"| CM={esc.confusion_matrix}"
                for esc in m.cost_scenarios
            ]
        lineas += respuesta.eventos
        lineas.append(f"Gráficos: {', '.join(respuesta.graficos)}")
        return lineas
