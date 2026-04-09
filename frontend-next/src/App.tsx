import { useState, useRef, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
    GraduationCap, FileText, Compass,
    User, Sparkles, ChevronRight, BookOpen,
    Clock, BrainCircuit, ListChecks, Map, ShieldCheck, Zap,
    Layers, Search, Database, Fingerprint
} from 'lucide-react'
import axios from 'axios'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

interface QuizQuestion {
    question: string
    options: { label: string; text: string }[]
    correctAnswer: string  // "A" … "E" (backend soru modu 5 şık üretir)
    explanation: string
    userAnswer?: string
    isAnswered?: boolean
}

/** LLM çıktısı: SORU [n]: … / A)-E) / DOGRU CEVAP / ACIKLAMA (prompts.py ile uyumlu) */
function parseExamQuizFromAnswer(raw: string): {
    question: string
    options: { label: string; text: string }[]
    correctAnswer: string
    explanation: string
} | null {
    const answer = raw.replace(/\r\n/g, '\n')
    const qMatch = answer.match(/SORU\s*(?:\[\s*\d+\s*\])?\s*:\s*([\s\S]*?)(?=\n\s*[A-E]\)\s)/i)
    const question = qMatch
        ? qMatch[1].trim().replace(/[ \t\f\v]+/g, ' ')
        : ''

    const optRe =
        /([A-E])\)\s*([\s\S]*?)(?=\n\s*[A-E]\)\s|\n\s*(?:DOĞRU|DOGRU)\s*CEVAP\s*:|\n\s*AÇIKLAMA\s*:|\n\s*ACIKLAMA\s*:|\s*$)/gi
    const options = Array.from(answer.matchAll(optRe)).map((m) => ({
        label: m[1].toUpperCase(),
        text: m[2].replace(/\s+/g, ' ').trim(),
    }))

    const correctMatch = answer.match(/(?:DOĞRU|DOGRU)\s*CEVAP\s*:\s*([A-E])/i)
    const correctAnswer = correctMatch ? correctMatch[1].toUpperCase() : 'A'

    const explMatch = answer.match(
        /(?:AÇIKLAMA|ACIKLAMA)\s*:\s*([\s\S]+?)(?=\n\s*SORU\s*(?:\[\s*\d+\s*\])?\s*:|$)/i
    )
    const explanation = explMatch
        ? explMatch[1].trim().replace(/[ \t\f\v]+/g, ' ')
        : 'Açıklama bulunamadı.'

    if (!question || options.length < 2) return null
    return { question, options, correctAnswer, explanation }
}

interface Message {
    role: 'user' | 'assistant'
    content: string
    sources?: any[]
    quiz?: QuizQuestion  // Yeni: quiz sorusu varsa
    learningPath?: {
        topic_map: string
        weekly_plan: string
        quiz_suggestions: string
    }
    timestamp: string
}

type Mode = 'smart-agent' | 'exam' | 'summarize' | 'learning-path'

export default function App() {
    const [messages, setMessages] = useState<Message[]>([])
    const [input, setInput] = useState('')
    const [isLoading, setIsLoading] = useState(false)
    const [activeMode, setActiveMode] = useState<Mode>('smart-agent')
    const [apiStatus, setApiStatus] = useState<'online' | 'offline' | 'checking'>('checking')
    const [sessionId] = useState(() => crypto.randomUUID())
    const [username] = useState('akademik_kullanici') // Şimdilik sabit, ilerine login eklenebilir
    const messagesEndRef = useRef<HTMLDivElement>(null)

    const scrollToBottom = () => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
    }

    useEffect(() => {
        // scrollToBottom() // Devre dışı - kullanıcı rahatsız olmasın
        checkApiStatus()
    }, [messages])

    // API base: dev default `/api` (Vite proxy -> localhost:8000); override with VITE_API_BASE
    const API_BASE = import.meta.env.VITE_API_BASE ?? '/api'

    const checkApiStatus = async () => {
        try {
            await axios.get(`${API_BASE}/status`)
            setApiStatus('online')
        } catch (e) {
            setApiStatus('offline')
        }
    }

    const handleSend = async (forcedInput?: string) => {
        const text = forcedInput || input
        if (!text.trim() || isLoading) return

        const userMessage: Message = {
            role: 'user',
            content: text,
            timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
        }
        setMessages(prev => [...prev, userMessage])
        setInput('')
        setIsLoading(true)

        try {
            let endpoint = `${API_BASE}/agent/ask`
            let payload: any = {
                question: text,
                chat_history: messages.slice(-6).filter(m => !m.learningPath).map(m => ({ role: m.role, content: m.content })),
                mode: 'general',
                session_id: sessionId,
                username: username
            }

            if (activeMode === 'exam') {
                endpoint = `${API_BASE}/ask`
                payload.mode = 'exam'
            } else if (activeMode === 'summarize') {
                endpoint = `${API_BASE}/summarize`
                payload = { text: text, summary_type: 'standard' }
            } else if (activeMode === 'learning-path') {
                endpoint = `${API_BASE}/learning-path`
                payload = { topic: text, student_level: 'orta' }
            }

            const response = await axios.post(endpoint, payload)

            const assistantMessage: Message = {
                role: 'assistant',
                content: '',
                timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
            }

            if (activeMode === 'summarize') {
                assistantMessage.content = response.data.summary || (typeof response.data === 'string' ? response.data : 'Özet oluşturulamadı.')
            } else if (activeMode === 'learning-path') {
                assistantMessage.content = `### Akademik Yol Haritası Üretildi\n\n"${text}" konusu için hazırlanan pedagojik içerik ve çalışma planı aşağıdadır. İlgili üniteler ve kaynak kitaplar otomatik olarak indekslenmiştir.`
                assistantMessage.learningPath = {
                    topic_map: response.data.topic_map,
                    weekly_plan: response.data.weekly_plan,
                    quiz_suggestions: response.data.quiz_suggestions
                }
                assistantMessage.sources = response.data.resources?.map((r: any) => ({ metadata: { source_file: r.file, page: r.page - 1 } }))
            } else if (activeMode === 'exam') {
                // Sınav modunda AI yanıtından quiz parse et
                const answer = response.data.answer

                // KONTROL: Kullanıcı zaten soru + şıklar mı yazmış?
                const userAskedFullQuestion = /[A-E]\)/i.test(text)

                if (userAskedFullQuestion) {
                    // Kullanıcı zaten soruyu + şıkları yazmış → Quiz gösterme, direkt cevap ver
                    assistantMessage.content = answer
                } else {
                    // Kullanıcı sadece konu vermiş → Quiz kartı göster
                    assistantMessage.content = "Sınav sorusu hazırlandı. Aşağıdaki şıklardan birini seçin:"

                    try {
                        const parsed = parseExamQuizFromAnswer(answer)
                        if (parsed) {
                            assistantMessage.quiz = {
                                ...parsed,
                                isAnswered: false
                            }
                        } else {
                            assistantMessage.content = answer
                        }
                    } catch {
                        assistantMessage.content = answer
                    }
                }

                // Sınav modunda kaynak gösterme - temiz görünsün
                // assistantMessage.sources = response.data.sources || []
            } else {
                assistantMessage.content = response.data.answer
                assistantMessage.sources = response.data.sources || []
            }

            setMessages(prev => [...prev, assistantMessage])
        } catch (error) {
            setMessages(prev => [...prev, {
                role: 'assistant',
                content: 'Sistem şu anda yanıt veremiyor. Lütfen API servisinin (8000) çalışır durumda olduğunu kontrol edin.',
                timestamp: 'HATA'
            }])
        } finally {
            setIsLoading(false)
        }
    }

    const handleQuizAnswer = (messageIndex: number, selectedAnswer: string) => {
        setMessages(prev => prev.map((msg, idx) => {
            if (idx === messageIndex && msg.quiz) {
                return {
                    ...msg,
                    quiz: {
                        ...msg.quiz,
                        userAnswer: selectedAnswer,
                        isAnswered: true
                    }
                }
            }
            return msg
        }))
    }

    return (
        <div className="mirleon-wrapper">
            <aside className="sidebar-container">
                <div className="brand-box">
                    <div className="brand-icon-wrapper">
                        <GraduationCap className="text-white" size={24} />
                    </div>
                    <div className="brand-text">Akıllı Öğrenme</div>
                </div>

                <nav className="flex-1">
                    <div className="text-[10px] font-extrabold text-[#64748b] uppercase tracking-widest mb-4 px-2">Modüller</div>
                    <SidebarLink icon={<BrainCircuit size={18} />} label="Akıllı Öğrenme Ajanı" active={activeMode === 'smart-agent'} onClick={() => { setActiveMode('smart-agent'); setMessages([]); }} />
                    <SidebarLink icon={<BookOpen size={18} />} label="Sınav Modu" active={activeMode === 'exam'} onClick={() => { setActiveMode('exam'); setMessages([]); }} />
                    <SidebarLink icon={<FileText size={18} />} label="Özet Analizi" active={activeMode === 'summarize'} onClick={() => { setActiveMode('summarize'); setMessages([]); }} />
                    <SidebarLink icon={<Compass size={18} />} label="Öğrenme Yolu" active={activeMode === 'learning-path'} onClick={() => { setActiveMode('learning-path'); setMessages([]); }} />
                </nav>

                <div className="mt-auto pt-4 border-t border-white/5">
                    <div className="flex items-center gap-3 px-1">
                        <div className="w-10 h-10 rounded-xl bg-red-500/10 flex items-center justify-center border border-red-500/20">
                            <User size={18} className="text-red-500" />
                        </div>
                        <div>
                            <p className="font-bold text-sm">Akademik Panel</p>
                            <p className="text-[9px] text-slate-500 font-bold uppercase">PROFESSIONAL LICENCE</p>
                        </div>
                    </div>
                </div>
            </aside>

            <main className="main-stage">
                <header className="top-bar">
                    <div className="flex items-center gap-4">
                        <div className="status-indicator">
                            <span className={`status-dot ${apiStatus === 'online' ? '' : 'bg-red-500 shadow-none'}`}></span>
                            SERVER: {apiStatus}
                        </div>
                        <h2 className="text-[10px] font-bold text-slate-500 uppercase tracking-widest">
                            {activeMode === 'smart-agent' ? 'Akıllı Öğrenme Ajanı' :
                                activeMode === 'exam' ? 'Sınav Modu' :
                                    activeMode === 'summarize' ? 'Özet Analizi' : 'Öğrenme Yolu'}
                        </h2>
                    </div>
                    <div className="flex gap-2">
                        <button className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-white/5 border border-white/5 text-[10px] font-bold hover:bg-white/10 transition-all uppercase">
                            <Layers size={12} /> Veri Kaynakları
                        </button>
                    </div>
                </header>

                <div className="content-scroller">
                    {messages.length === 0 && <WelcomeView activeMode={activeMode} onSuggest={(txt) => setInput(txt)} />}

                    <div className="w-full max-w-4xl mx-auto py-8">
                        <AnimatePresence>
                            {messages.map((msg, idx) => (
                                <motion.div
                                    key={idx}
                                    initial={{ opacity: 0, scale: 0.98, y: 10 }}
                                    animate={{ opacity: 1, scale: 1, y: 0 }}
                                    className={`chat-bubble ${msg.role === 'user' ? 'bubble-user' : 'bubble-ai'}`}
                                >
                                    <div className="bubble-wrap">
                                        <div className="markdown-content">
                                            <ReactMarkdown remarkPlugins={[remarkGfm]}>
                                                {msg.content}
                                            </ReactMarkdown>
                                        </div>

                                        {msg.learningPath && (
                                            <div className="mt-6 space-y-4">
                                                <DisplayCard icon={<Map size={16} />} title="Konu Ontolojisi" content={msg.learningPath.topic_map} color="#e53e3e" />
                                                <DisplayCard icon={<Clock size={16} />} title="Haftalık Ders Takvimi" content={msg.learningPath.weekly_plan} color="#f6ad55" />
                                                <DisplayCard icon={<ListChecks size={16} />} title="Değerlendirme Soruları" content={msg.learningPath.quiz_suggestions} color="#4299e1" />
                                            </div>
                                        )}

                                        {msg.quiz && (
                                            <QuizCard quiz={msg.quiz} onAnswer={(answer) => handleQuizAnswer(idx, answer)} />
                                        )}

                                        {msg.sources && msg.sources.length > 0 && (
                                            <div className="source-panel">
                                                {msg.sources.map((src: any, sIdx: number) => (
                                                    <div key={sIdx} className="source-item">
                                                        <div className="flex items-center gap-2 text-red-500 font-extrabold text-[9px] mb-2 uppercase tracking-tighter">
                                                            <ShieldCheck size={12} /> VERIFIED SOURCE-{sIdx + 1}
                                                        </div>
                                                        <p className="truncate opacity-70 font-semibold" title={src.metadata.source_file}>{src.metadata.source_file}</p>
                                                        <p className="text-[9px] text-slate-500 font-bold mt-1">Page {src.metadata.page + 1}</p>
                                                    </div>
                                                ))}
                                            </div>
                                        )}
                                        <div className={`mt-4 text-[9px] font-bold opacity-20 ${msg.role === 'user' ? 'text-right' : 'text-left'}`}>
                                            MIRLEON_TRACE_ID: {Math.random().toString(36).substr(2, 9).toUpperCase()} / {msg.timestamp}
                                        </div>
                                    </div>
                                </motion.div>
                            ))}
                        </AnimatePresence>

                        {isLoading && (
                            <div className="chat-bubble bubble-ai">
                                <div className="bubble-wrap flex items-center gap-3 py-4 px-6">
                                    <div className="flex gap-1.5">
                                        <span className="w-1.5 h-1.5 rounded-full bg-red-500 animate-pulse"></span>
                                        <span className="w-1.5 h-1.5 rounded-full bg-red-500 animate-pulse [animation-delay:0.2s]"></span>
                                        <span className="w-1.5 h-1.5 rounded-full bg-red-500 animate-pulse [animation-delay:0.4s]"></span>
                                    </div>
                                    <span className="text-[12px] font-bold text-slate-500 tracking-widest">SENTEZLENİYOR...</span>
                                </div>
                            </div>
                        )}
                        <div ref={messagesEndRef} />
                    </div>
                </div>

                <div className="control-dock">
                    <div className="dock-content">
                        <div className="command-input-group">
                            <Search className="text-slate-600 ml-3" size={18} />
                            <input
                                type="text"
                                className="main-input"
                                placeholder={
                                    activeMode === 'exam' ? "Konu adı verin (soru üretilsin) veya soruyu yazın (çözülsün)..." :
                                        activeMode === 'summarize' ? "Metin girişi yapın..." :
                                            activeMode === 'learning-path' ? "Hangi ders için rota oluşturulsun? (örn: Anayasa Hukuku)..." :
                                                "Akademik araştırmanızı başlatın..."
                                }
                                value={input}
                                onChange={(e) => setInput(e.target.value)}
                                onKeyDown={(e) => e.key === 'Enter' && handleSend()}
                            />
                            <button onClick={() => handleSend()} disabled={isLoading || !input.trim()} className="action-trigger">
                                <Zap size={18} />
                            </button>
                        </div>
                        <div className="flex justify-center gap-6 mt-4">
                            <StatusToken icon={<BrainCircuit size={10} />} label="Neural Search" />
                            <StatusToken icon={<Database size={10} />} label="Hybrid RAG" />
                            <StatusToken icon={<Fingerprint size={10} />} label="Academic Verified" />
                        </div>
                    </div>
                </div>
            </main>
        </div>
    )
}

function SidebarLink({ icon, label, active = false, onClick }: { icon: React.ReactNode, label: string, active?: boolean, onClick?: () => void }) {
    return (
        <div onClick={onClick} className={`sidebar-link ${active ? 'active' : ''}`}>
            {icon}
            <span>{label}</span>
        </div>
    )
}

function DisplayCard({ icon, title, content, color }: { icon: React.ReactNode, title: string, content: string, color: string }) {
    return (
        <div className="academic-card group" style={{ borderLeftColor: color }}>
            <div className="academic-card-header" style={{ color }}>
                <div className="p-2 rounded-lg bg-white/5 group-hover:bg-white/10 transition-colors">
                    {icon}
                </div>
                <span>{title}</span>
            </div>
            <div className="markdown-content card-body">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>
                    {content}
                </ReactMarkdown>
            </div>
        </div>
    )
}

function StatusToken({ icon, label }: { icon: React.ReactNode, label: string }) {
    return (
        <div className="flex items-center gap-1.5 text-[9px] font-extrabold text-slate-600 uppercase tracking-widest">
            {icon} {label}
        </div>
    )
}

function WelcomeView({ activeMode, onSuggest }: { activeMode: Mode, onSuggest: (txt: string) => void }) {
    const getContent = () => {
        switch (activeMode) {
            case 'smart-agent':
                return {
                    badge: "Akıllı Öğrenme Ajanı",
                    title: "Ders Kitabınızdan \n Derinlemesine Yanıt",
                    desc: "İndekslenmiş Bilgi Sistemleri kitabından RAG ile yanıt; kaynak pasajlarıyla desteklenir.",
                    features: [
                        { title: "Kavram Tanımı", icon: <Search size={24} />, desc: "Veri ambarı, ERP, bulut gibi terimleri kitaba dayanarak açıklar.", suggest: "Veri ambarı (data warehouse) nedir? OLTP sistemlerden farkını maddeler halinde anlat." },
                        { title: "Ünite Özeti", icon: <BookOpen size={24} />, desc: "Seçtiğiniz bölümü ders diliyle yapılandırılmış özetler.", suggest: "İşletim sistemleri ve orta katman yazılımları ünitesinin ana fikirlerini ve öğrenme çıktılarını özetle." },
                        { title: "Karşılaştırma", icon: <BrainCircuit size={24} />, desc: "OLTP/OLAP, ağ türleri gibi konularda karşılaştırmalı anlatım.", suggest: "OLTP ile OLAP sistemlerini işlev, veri yapısı ve kullanım amacı açısından karşılaştır." },
                        { title: "Güvenlik & Yedekleme", icon: <ShieldCheck size={24} />, desc: "Bilgi güvenliği, kontrol ve yedekleme kavramlarını özetler.", suggest: "Bilgi güvenliğinde gizlilik, bütünlük ve erişilebilirlik ilkelerini; yedekleme türlerini kitaptaki çerçevede özetle." }
                    ]
                }
            case 'exam':
                return {
                    badge: "Sınav Modu",
                    title: "Sınav Soruları \n Oluştur & Çöz",
                    desc: "Kitap içeriğine dayalı çoktan seçmeli üretin veya kendi sorunuzu yapıştırıp çözüm isteyin.",
                    features: [
                        { title: "Konudan Soru Üret", icon: <Sparkles size={24} />, desc: "Ünite veya konu adı yazın; A–E şıklı soru üretilir.", suggest: "Bilgi güvenliği ve iç kontrol konusundan 2 adet çoktan seçmeli sınav sorusu üret." },
                        { title: "Soruyu Çözümle", icon: <ListChecks size={24} />, desc: "Şıkları yapıştırın; doğru cevap ve gerekçe üretilir.", suggest: "Bilişim devriminin işletmelere etkisi aşağıdakilerden hangisidir?\nA) Toprak ve tarımsal ürünlerin değerli olması\nB) Makine gücünün insan kol gücünün yerine geçmesi\nC) Veri ve bilginin en değerli kaynak haline gelmesi\nD) Büyük sanayi tesislerine sahip olmanın zorunluluğu\nE) Fiziksel ürün üretiminin artması\n\nDoğru şıkkı kitaptaki kavramlara dayanarak gerekçesiyle açıkla." }
                    ]
                }
            case 'summarize':
                return {
                    badge: "Özet Modu",
                    title: "Kitap İçeriğini \n Yapılandırılmış Özetle",
                    desc: "Girdiğiniz konu veya metin, indekslenmiş ders kitabı bağlamında özetlenir.",
                    features: [
                        { title: "Bölüm Özeti", icon: <FileText size={24} />, desc: "Belirttiğiniz üniteyi madde madde, ders dilinde özetler.", suggest: "Karar destek sistemleri ve iş zekası ünitesini öğrenme çıktıları çerçevesinde 5–7 madde halinde özetle." },
                        { title: "Kavram Kartları", icon: <ListChecks size={24} />, desc: "Terimleri kısa tanım ve ayırt edici notlarla listeler.", suggest: "Veri, bilgi, bilgi sistemi ve enformasyon kavramlarını kitaptaki tanımlara uygun şekilde tek tek açıkla; aralarındaki farkları vurgula." }
                    ]
                }
            case 'learning-path':
                return {
                    badge: "Öğrenme Modu",
                    title: "Çalışma Planı \n ve Konu Rotası",
                    desc: "Kitaptaki üniteler, tanımlar ve quiz başlıklarından yola çıkan çalışma yolu önerileri.",
                    features: [
                        { title: "Haftalık Çalışma", icon: <Clock size={24} />, desc: "Süreye göre okuma, tekrar ve test adımları.", suggest: "10 günde 'Veri ve Bilgi Kavramları' ile 'Bilgisayar ve İletişim Ağları' ünitelerini bitirmek için günlük çalışma planı çıkar." },
                        { title: "Konu Haritası", icon: <Map size={24} />, desc: "Üniteler arası ön bilgi ve sıra önerisi.", suggest: "Veri tabanı yönetimi, SQL ve iş zekası konularını birbirine bağlayan bir öğrenme rotası ve ön koşul sırası öner." }
                    ]
                }
            default:
                return {
                    badge: "Akıllı Öğrenme Ajanı",
                    title: "Ders Kitabınızdan \n Derinlemesine Yanıt",
                    desc: "İndekslenmiş Bilgi Sistemleri kitabından RAG ile yanıt.",
                    features: [
                        { title: "Kavram Tanımı", icon: <Search size={24} />, desc: "Kitaba dayalı kısa ve net tanımlar.", suggest: "Bulut bilişim (cloud computing) hizmet modellerini (IaaS, PaaS, SaaS) kitaptaki çerçevede özetle." },
                        { title: "Ünite Özeti", icon: <BookOpen size={24} />, desc: "Seçtiğiniz bölümü ders diliyle özetler.", suggest: "İletişim, e-iş ve e-ticaret ünitesinin işletme açısından ana faydalarını maddeler halinde anlat." }
                    ]
                }
        }
    }

    const content = getContent();

    return (
        <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            className="hero-box"
        >
            <div className="hero-badge">{content.badge}</div>
            <h1 className="hero-main-title">{content.title.split('\n').map((line, i) => (
                <span key={i}>{line}<br /></span>
            ))}</h1>
            <p className="hero-desc">{content.desc}</p>
            <div className="feature-grid">
                {content.features.map((f, i) => (
                    <FeatureCard key={i} title={f.title} icon={f.icon} desc={f.desc} onClick={() => onSuggest(f.suggest)} />
                ))}
            </div>
        </motion.div>
    )
}

function FeatureCard({ title, icon, desc, onClick }: { title: string, icon: React.ReactNode, desc: string, onClick: () => void }) {
    return (
        <div className="feature-tile group" onClick={onClick}>
            {icon}
            <h3>{title}</h3>
            <p>{desc}</p>
            <div className="mt-auto pt-4 flex justify-end opacity-0 group-hover:opacity-100 transition-opacity">
                <ChevronRight size={20} className="text-red-500" />
            </div>
        </div>
    )
}

function QuizCard({ quiz, onAnswer }: { quiz: QuizQuestion, onAnswer: (answer: string) => void }) {
    return (
        <div className="quiz-container">
            <div className="flex items-center gap-2 text-amber-500 font-extrabold text-[10px] mb-5 uppercase tracking-widest">
                <ListChecks size={14} /> SINAV SORUSU
            </div>

            <h3 className="quiz-question">{quiz.question}</h3>

            <div className="quiz-options">
                {quiz.options.map((opt, idx) => {
                    const isSelected = quiz.userAnswer === opt.label
                    const isCorrect = opt.label === quiz.correctAnswer
                    const showResult = quiz.isAnswered

                    let className = "quiz-option"
                    if (showResult) {
                        if (isCorrect) className += " correct"
                        else if (isSelected && !isCorrect) className += " wrong"
                    }

                    return (
                        <button
                            key={idx}
                            onClick={() => !quiz.isAnswered && onAnswer(opt.label)}
                            disabled={quiz.isAnswered}
                            className={className}
                        >
                            <span className="quiz-option-label">{opt.label}</span>
                            <span>{opt.text}</span>
                            {showResult && isCorrect && <span className="quiz-status-icon">✓</span>}
                            {showResult && isSelected && !isCorrect && <span className="quiz-status-icon">✗</span>}
                        </button>
                    )
                })}
            </div>

            {quiz.isAnswered && (
                <motion.div
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    className="quiz-explanation"
                >
                    <div className="quiz-explanation-title">
                        <Sparkles size={12} /> Açıklama
                    </div>
                    <p className="quiz-explanation-text">{quiz.explanation}</p>
                </motion.div>
            )}
        </div>
    )
}

