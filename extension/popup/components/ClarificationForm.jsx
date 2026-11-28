import { useState } from "react";
import { Button } from "./Button.jsx";

export function ClarificationForm({ questions, busy, onAnswer, onCancel }) {
    const [answers, setAnswers] = useState(() => questions.map(() => ""));
    return <form onSubmit={event => { event.preventDefault(); onAnswer(answers); }} className="space-y-4 rounded-xl border border-amber-200 bg-amber-50 p-5">
        <h2 className="font-semibold">A few details need clarification</h2>
        <p className="text-sm text-slate-600">Answer below, then review the proposed events. Nothing has been saved.</p>
        {questions.map((question, index) => <label key={index} className="block text-sm font-medium" htmlFor={`answer-${index}`}>
            {question}
            <textarea id={`answer-${index}`} required maxLength={2000} rows={2} disabled={busy}
                className="mt-2 w-full rounded-lg border border-slate-300 bg-white p-3 font-normal"
                value={answers[index]} onChange={event => setAnswers(answers.map((answer, i) => i === index ? event.target.value : answer))} />
        </label>)}
        <Button type="submit" disabled={busy || answers.some(answer => !answer.trim())}>{busy ? "Checking your answers..." : "Continue to review"}</Button>
        <button type="button" disabled={busy} onClick={onCancel} className="text-sm text-slate-600 underline">Cancel</button>
    </form>;
}
