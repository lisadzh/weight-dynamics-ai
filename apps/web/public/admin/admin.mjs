const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map((el) => [el.id, el]));
const base = '/api/v1/admin/users';
const limit = 20;
let token = '';
let offset = 0;
let filter = "";
let returnFocus = null;
let selected = null;
let busy = false;
const diaryFields = {
  calories_kcal: 'ккал', protein_g: 'білки, г', carbohydrates_g: 'вуглеводи, г', fat_g: 'жири, г',
  water_ml: 'вода, мл', steps: 'кроки', active_minutes: 'активність, хв',
  sleep_minutes: 'сон, хв', stress_level: 'стрес',
};

function status(message, error = false) {
  ui.status.textContent = message;
  ui.status.dataset.error = String(error);
}
function showLogin() {
  token = ''; offset = 0; selected = null; filter = ''; returnFocus = null;
  ui.search.reset();
  ui.entry.hidden = false;
  ui.login.hidden = false;
  ui.accounts.hidden = ui.logout.hidden = ui.selected.hidden = true;
  ui.rows.replaceChildren(); ui.records.replaceChildren(); ui.edit.reset(); ui.create.reset();
  ui['account-title'].textContent = '';
}
async function request(path, { method = 'GET', body } = {}) {
  const response = await fetch(path, {
    method, cache: 'no-store', signal: AbortSignal.timeout(15000),
    headers: {
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...(body && !(body instanceof URLSearchParams) ? { 'Content-Type': 'application/json' } : {}),
    },
    body: body instanceof URLSearchParams ? body : body ? JSON.stringify(body) : undefined,
  });
  if (response.status === 401) {
    const expired = Boolean(token);
    showLogin();
    throw new Error(expired ? 'Сесія завершилася. Увійдіть знову.' : 'Перевірте пошту та пароль.');
  }
  if (response.status === 403) { showLogin(); throw new Error('Потрібен обліковий запис адміністратора.'); }
  if (response.status === 422) throw new Error('Перевірте введені дані.');
  if (response.status === 409) {
    const data = await response.json();
    throw new Error(data.detail === 'Email is already registered.'
      ? 'Ця адреса вже використовується.' : 'Цей обліковий запис не можна змінити тут.');
  }
  if (!response.ok) throw new Error('Не вдалося виконати дію. Оновіть список і спробуйте ще раз.');
  return response.json();
}
async function run(action) {
  if (busy) return;
  busy = true;
  status('Виконуємо…');
  try { await action(); }
  catch (error) {
    status(error instanceof TypeError || error.name === 'TimeoutError'
      ? 'Сервер не відповів. Перевірте стан перед повторенням дії.' : error.message, true);
  } finally { busy = false; }
}
function selectAccount(user, moveFocus = true) {
  selected = user;
  ui.selected.hidden = false;
  ui['account-title'].textContent = user.email;
  ui.edit.hidden = user.is_admin;
  ui.edit.elements.email.value = user.email;
  ui.edit.elements.active.checked = user.is_active;
  ui.records.replaceChildren();
  ui.weights.setAttribute("aria-pressed", "false");
  ui.diary.setAttribute("aria-pressed", "false");
  if (moveFocus) ui['account-title'].focus();
}
function makeButton(label, action) {
  const button = document.createElement('button');
  button.type = 'button'; button.textContent = label;
  button.addEventListener('click', action);
  return button;
}
async function loadAccounts(start = offset, query = filter) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(start), q: query });
  const result = await request(`${base}?${params}`);
  filter = query;
  offset = start;
  ui.rows.replaceChildren();
  for (const user of result.items) {
    const row = ui.rows.insertRow();
    const account = row.insertCell();
    const email = document.createElement('strong');
    email.textContent = user.email; account.append(email);
    if (user.profile?.display_name) {
      const name = document.createElement('small');
      name.textContent = user.profile.display_name; account.append(name);
    }
    row.insertCell().textContent = user.is_admin ? 'Адміністратор' : 'Користувач';
    const badge = document.createElement('span');
    badge.className = `badge ${user.is_active ? '' : 'badge-inactive'}`;
    badge.textContent = user.is_active ? 'Активний' : 'Неактивний'; row.insertCell().append(badge);
    const open = makeButton('Відкрити', () => { if (!busy) { returnFocus = open; selectAccount(user); } });
    open.className = 'quiet'; open.setAttribute('aria-label', `Відкрити ${user.email}`);
    row.insertCell().append(open);
  }
  ui.page.textContent = result.items.length ? `${offset + 1}–${offset + result.items.length} із ${result.total}` : 'Записів немає';
  ui.prev.disabled = offset === 0;
  ui.next.disabled = offset + limit >= result.total;
  ui.accounts.hidden = ui.logout.hidden = false;
  ui.entry.hidden = true;
  ui.login.hidden = true;
}
async function loadRecords(kind, start = 0) {
  if (!selected) return;
  const result = await request(`${base}/${selected.id}/${kind}?limit=${limit}&offset=${start}`);
  ui.weights.setAttribute('aria-pressed', String(kind === 'weight-measurements'));
  ui.diary.setAttribute('aria-pressed', String(kind === 'daily-health-records'));
  const heading = document.createElement('h3');
  heading.textContent = kind === 'weight-measurements' ? 'Вимірювання ваги' : 'Щоденні записи';
  ui.records.replaceChildren(heading);
  if (!result.items.length) ui.records.append('Записів немає.');
  for (const item of result.items) {
    const record = document.createElement('p');
    record.className = 'record';
    record.textContent = kind === 'weight-measurements'
      ? `${new Date(item.measured_at).toLocaleString('uk-UA', { timeZone: selected.profile?.timezone ?? 'UTC' })} · ${item.weight_kg} кг`
      : `${item.record_date} · ${Object.entries(diaryFields).filter(([key]) => item[key] != null).map(([key, label]) => `${label}: ${item[key]}`).join(' · ')}`;
    if (item.note) record.append(document.createElement('br'), item.note);
    ui.records.append(record);
  }
  const controls = document.createElement('div'); controls.className = 'pager';
  if (start > 0) controls.append(makeButton('Попередні записи', () => run(() => loadRecords(kind, Math.max(0, start - limit)))));
  if (start + limit < result.total) controls.append(makeButton('Наступні записи', () => run(() => loadRecords(kind, start + limit))));
  ui.records.append(controls); status('Історію завантажено.');
}
ui.login.addEventListener('submit', (event) => {
  event.preventDefault();
  void run(async () => {
    const form = new FormData(ui.login);
    const result = await request('/api/v1/auth/login', { method: 'POST', body: new URLSearchParams({ username: form.get('email'), password: form.get('password') }) });
    token = result.access_token;
    try { await loadAccounts(0); } catch (error) { showLogin(); throw error; }
    ui.login.reset(); status('Вхід виконано.');
  });
});
ui.logout.addEventListener('click', () => { if (!busy) { showLogin(); status('Ви вийшли.'); ui.login.elements.email.focus(); } });
ui.refresh.addEventListener('click', () => run(async () => { await loadAccounts(); status('Список оновлено.'); }));
ui.prev.addEventListener('click', () => run(async () => { await loadAccounts(Math.max(0, offset - limit)); status('Список оновлено.'); }));
ui.next.addEventListener('click', () => run(async () => { await loadAccounts(offset + limit); status('Список оновлено.'); }));
ui.create.addEventListener('submit', (event) => {
  event.preventDefault();
  void run(async () => {
    const data = new FormData(ui.create);
    await request(base, { method: 'POST', body: { email: data.get('email'), password: data.get('password') } });
    ui.create.reset(); await loadAccounts(0); status('Обліковий запис створено.');
  });
});
ui.edit.addEventListener('submit', (event) => {
  event.preventDefault();
  if (!selected || busy) return;
  const active = ui.edit.elements.active.checked;
  if (!active && selected.is_active && !window.confirm('Деактивувати обліковий запис? Користувач втратить доступ.')) return;
  void run(async () => {
    const user = await request(`${base}/${selected.id}`, { method: 'PATCH', body: { email: ui.edit.elements.email.value, is_active: active } });
    selectAccount(user, false); await loadAccounts(); status('Зміни збережено.');
  });
});
ui.weights.addEventListener('click', () => run(() => loadRecords('weight-measurements')));
ui.diary.addEventListener('click', () => run(() => loadRecords('daily-health-records')));

ui.search.addEventListener('submit', (event) => {
  event.preventDefault();
  void run(async () => { await loadAccounts(0, ui.search.elements.q.value.trim()); status('Результати пошуку оновлено.'); });
});
ui['clear-search'].addEventListener('click', () => run(async () => {
  await loadAccounts(0, ''); ui.search.reset(); status('Пошук скинуто.');
}));
ui['close-account'].addEventListener('click', () => {
  if (busy) return;
  selected = null; ui.selected.hidden = true; ui.records.replaceChildren();
  ui['account-title'].textContent = ''; ui.edit.reset();
  (returnFocus?.isConnected ? returnFocus : ui.refresh).focus(); returnFocus = null;
});
