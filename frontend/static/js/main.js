/**
 * FreshKart — Professional Storefront JavaScript
 * Product rendering with images, category filtering, cart, and simulation.
 */

// ─── State ──────────────────────────────────
let products = [];
let cart = {};
let autoSimInterval = null;
let activeCategory = "all";

// ─── DOM Ready ──────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
    loadProducts();
    loadMarketStatus();
    renderCart();
});

// ─── API Helper ─────────────────────────────
async function api(url, opts) {
    const res = await fetch(url, opts);
    return res.json();
}

// ─── Products ───────────────────────────────
async function loadProducts() {
    products = await api("/api/products");
    renderProducts();
}

function filterCategory(cat, btn) {
    activeCategory = cat;
    document.querySelectorAll(".category-pill").forEach(p => p.classList.remove("active"));
    if (btn) btn.classList.add("active");
    renderProducts();
}

function getFilteredProducts() {
    if (activeCategory === "all") return products;
    if (activeCategory === "seasonal") return products.filter(p => p.in_season);
    return products.filter(p => p.category === activeCategory);
}

function renderProducts() {
    const grid = document.getElementById("product-grid");
    if (!grid) return;
    const filtered = getFilteredProducts();

    if (filtered.length === 0) {
        grid.innerHTML = `<p style="color:#999; grid-column:1/-1; text-align:center; padding:2rem;">No products found in this category.</p>`;
        return;
    }

    grid.innerHTML = filtered.map(p => {
        const inCart = cart[p.id] || 0;
        const freshnessClass = p.freshness > 0.6 ? "good" : p.freshness > 0.3 ? "ok" : "bad";
        const freshnessWidth = Math.max(0, Math.min(100, p.freshness * 100));
        const priceChanged = Math.abs(p.current_price - p.seasonal_base) > 0.5;

        // Badges
        let badges = "";
        if (p.discount_pct > 0)
            badges += `<span class="discount-badge">${p.discount_pct.toFixed(0)}% OFF</span>`;
        if (p.season !== "all_year" && p.in_season)
            badges += `<span class="season-badge">${p.season_label}</span>`;
        if (!p.in_season && p.season !== "all_year")
            badges += `<span class="off-season-badge">Off Season</span>`;

        // Price display
        let priceHTML = `<span class="current-price">₹${p.current_price.toFixed(0)}</span>`;
        if (p.discount_pct > 0) {
            priceHTML += `<span class="base-price">₹${p.seasonal_base.toFixed(0)}</span>`;
        } else if (p.price_up_pct > 0) {
            priceHTML += `<span class="price-up-tag">+${p.price_up_pct.toFixed(0)}%</span>`;
        }

        return `
        <div class="product-card" data-id="${p.id}" data-category="${p.category}">
            <div class="product-img-wrap">
                ${p.image
                    ? `<img src="${p.image}" alt="${p.name}" loading="lazy"
                           onerror="this.parentElement.innerHTML='<div class=img-fallback>${p.category==='fruit'?'&#x1F34E;':'&#x1F96C;'}</div>'" />`
                    : `<div class="img-fallback">${p.category === 'fruit' ? '&#x1F34E;' : '&#x1F96C;'}</div>`
                }
                ${badges ? `<div class="badge-row">${badges}</div>` : ""}
            </div>
            <div class="product-name">${p.name}</div>
            <div class="product-unit">1 ${p.unit}</div>
            <div class="price-row">${priceHTML}</div>
            <div class="meta-row">
                <span>Stock: ${p.stock}</span>
                <span>Fresh: ${(p.freshness * 100).toFixed(0)}%</span>
            </div>
            <div class="freshness-bar"><div class="fill ${freshnessClass}" style="width:${freshnessWidth}%"></div></div>
            ${inCart === 0
                ? `<button class="add-btn" onclick="addToCart('${p.id}')">ADD</button>`
                : `<div class="qty-controls">
                        <button onclick="changeQty('${p.id}', -1)">&minus;</button>
                        <span class="qty">${inCart}</span>
                        <button onclick="changeQty('${p.id}', 1)">&plus;</button>
                   </div>`
            }
        </div>`;
    }).join("");
}

// ─── Cart ───────────────────────────────────
function addToCart(id) {
    cart[id] = (cart[id] || 0) + 1;
    renderProducts();
    renderCart();
    const name = id.replace(/_/g, " ");
    showToast(`Added ${name} to cart`);
}

function changeQty(id, delta) {
    cart[id] = Math.max(0, (cart[id] || 0) + delta);
    if (cart[id] === 0) delete cart[id];
    renderProducts();
    renderCart();
}

function renderCart() {
    const badge = document.getElementById("cart-badge");
    const totalItems = Object.values(cart).reduce((s, q) => s + q, 0);
    if (badge) {
        badge.textContent = totalItems;
        badge.style.display = totalItems > 0 ? "flex" : "none";
    }

    const container = document.getElementById("cart-items");
    if (!container) return;

    if (totalItems === 0) {
        container.innerHTML = `<div class="cart-empty"><div class="empty-icon">&#x1F6D2;</div><p>Your cart is empty</p></div>`;
        document.getElementById("cart-total-amount").textContent = "₹0.00";
        return;
    }

    let total = 0;
    container.innerHTML = Object.entries(cart).map(([id, qty]) => {
        const p = products.find(x => x.id === id);
        if (!p) return "";
        const sub = p.current_price * qty;
        total += sub;
        return `
        <div class="cart-item">
            ${p.image
                ? `<img class="cart-img" src="${p.image}" alt="${p.name}" onerror="this.style.display='none'" />`
                : ``}
            <div class="item-info">
                <div class="item-name">${p.name}</div>
                <div class="item-price">₹${p.current_price.toFixed(0)} × ${qty}</div>
            </div>
            <div class="item-qty">
                <button onclick="changeQty('${id}', -1)">&minus;</button>
                <span class="qty-val">${qty}</span>
                <button onclick="changeQty('${id}', 1)">&plus;</button>
            </div>
            <div class="item-subtotal">₹${sub.toFixed(0)}</div>
        </div>`;
    }).join("");

    document.getElementById("cart-total-amount").textContent = `₹${total.toFixed(2)}`;
}

function toggleCart() {
    document.getElementById("cart-overlay").classList.toggle("open");
    document.getElementById("cart-sidebar").classList.toggle("open");
}

function closeCart() {
    document.getElementById("cart-overlay").classList.remove("open");
    document.getElementById("cart-sidebar").classList.remove("open");
}

// ─── Checkout ───────────────────────────────
async function checkout() {
    const items = Object.entries(cart).map(([id, qty]) => ({ id, qty }));
    if (items.length === 0) return;

    const btn = document.getElementById("checkout-btn");
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> Placing…';

    const order = await api("/api/order", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items }),
    });

    cart = {};
    renderProducts();
    renderCart();
    closeCart();

    btn.disabled = false;
    btn.textContent = "Place Order";

    document.getElementById("order-total").textContent = `₹${order.total.toFixed(2)}`;
    document.getElementById("order-id").textContent = `#${order.order_id}`;
    document.getElementById("order-modal").classList.add("open");
}

function closeModal() {
    document.getElementById("order-modal").classList.remove("open");
}

// ─── Market Status ──────────────────────────
async function loadMarketStatus() {
    const s = await api("/api/market-status");
    const el = document.getElementById("market-status");
    if (!el) return;

    const seasonColors = { winter: "#3b82f6", summer: "#f59e0b", monsoon: "#06b6d4", autumn: "#f97316" };
    const seasonIcon = { winter: "&#x2744;", summer: "&#x2600;", monsoon: "&#x1F327;", autumn: "&#x1F342;" };

    el.innerHTML = `
        <span class="badge">${s.time_of_day}</span>
        <span class="badge day">${s.day_type}</span>
        <span class="badge weather">${s.weather}</span>
        <span class="badge season">${seasonIcon[s.current_season] || ""} ${s.current_season.charAt(0).toUpperCase() + s.current_season.slice(1)}</span>
        <span style="font-size:.75rem;color:#999;">Day ${s.simulation_day} &middot; Step ${s.simulation_step}</span>
    `;
}

// ─── Simulation Controls ────────────────────
async function simTick() {
    await api("/api/tick", { method: "POST" });
    await Promise.all([loadProducts(), loadMarketStatus()]);
}

function toggleAutoSim() {
    const btn = document.getElementById("auto-sim-btn");
    if (autoSimInterval) {
        clearInterval(autoSimInterval);
        autoSimInterval = null;
        btn.textContent = "Auto";
        btn.classList.add("secondary");
    } else {
        autoSimInterval = setInterval(simTick, 2000);
        btn.textContent = "Pause";
        btn.classList.remove("secondary");
    }
}

async function trainModel() {
    const btn = document.getElementById("train-btn");
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> Training…';

    await api("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ episodes: 200 }),
    });

    const poll = setInterval(async () => {
        const status = await api("/api/train/status");
        if (!status.in_progress) {
            clearInterval(poll);
            btn.disabled = false;
            btn.textContent = "Train RL";
            showToast("Model training completed!");
            loadProducts();
        }
    }, 3000);
}

// ─── Toast ──────────────────────────────────
function showToast(msg) {
    const container = document.getElementById("toast-container");
    if (!container) return;
    const toast = document.createElement("div");
    toast.className = "toast";
    toast.textContent = msg;
    container.appendChild(toast);
    setTimeout(() => toast.remove(), 3000);
}
